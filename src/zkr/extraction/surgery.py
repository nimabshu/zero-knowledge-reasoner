"""Weight-level knowledge-stripping surgeries for pretrained Transformer LLMs.

Implements reversible, zero-inference-overhead weight edits on SwiGLU / Llama-family MLPs
(Qwen2.5, SmolLM2, Llama, Mistral, Gemma):
  1. Layer-band MLP attenuation (scale W_down by alpha)
  2. LASER / SVD rank reduction (keep top-k singular modes) AND Anti-SVD control (drop top-k)
  3. Contrastive Knowledge-Nullspace Projection (KNP): generalized eigen-subspace erasure
     using calibration factual vs. abstract-reasoning MLP outputs (both whitened & orthogonal)
  4. Contrastive FFN Neuron Pruning (CNP): zeroing neurons with highest Fact/Reason activation
     energy ratio (plus random-neuron & Fact-only PCA ablations)
  5. Layer-band Attention attenuation (negative control: verifies attention vs MLP roles)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch


def get_transformer_layers(model):
    """Return ModuleList of decoder layers for Qwen2 / Llama / SmolLM2 / Mistral / Gemma."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported model architecture: {type(model)}")


class WeightBackup:
    """Stores clean CPU snapshots of modified linear weights for fast exact restoration."""

    def __init__(self, model):
        self.model = model
        self.layers = get_transformer_layers(model)
        self._mlp_down: Dict[int, torch.Tensor] = {}
        self._attn_o: Dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layers):
            self._mlp_down[idx] = layer.mlp.down_proj.weight.detach().cpu().clone()
            self._attn_o[idx] = layer.self_attn.o_proj.weight.detach().cpu().clone()

    @torch.no_grad()
    def restore(self):
        for idx, layer in enumerate(self.layers):
            layer.mlp.down_proj.weight.copy_(self._mlp_down[idx].to(layer.mlp.down_proj.weight.device))
            layer.self_attn.o_proj.weight.copy_(self._attn_o[idx].to(layer.self_attn.o_proj.weight.device))


def layer_band_indices(num_layers: int, band: str) -> List[int]:
    t1 = num_layers // 3
    t2 = (2 * num_layers) // 3
    if band == "early":
        return list(range(0, t1))
    if band == "mid":
        return list(range(t1, t2))
    if band == "late":
        return list(range(t2, num_layers))
    if band == "early_mid":
        return list(range(0, t2))
    if band == "mid_late":
        return list(range(t1, num_layers))
    if band == "all":
        return list(range(0, num_layers))
    raise ValueError(f"Unknown layer band: {band}")


@torch.no_grad()
def apply_mlp_scale(model, layer_indices: Sequence[int], alpha: float):
    layers = get_transformer_layers(model)
    for idx in layer_indices:
        layers[idx].mlp.down_proj.weight.mul_(alpha)


@torch.no_grad()
def apply_attn_scale(model, layer_indices: Sequence[int], alpha: float):
    layers = get_transformer_layers(model)
    for idx in layer_indices:
        layers[idx].self_attn.o_proj.weight.mul_(alpha)


@torch.no_grad()
def apply_mlp_svd(
    model,
    layer_indices: Sequence[int],
    keep_fraction: float,
    mode: str = "top",  # "top" (LASER) or "drop_top" (anti-SVD control)
):
    """Replace down_proj weights in selected layers with truncated SVD approximation."""
    layers = get_transformer_layers(model)
    for idx in layer_indices:
        W = layers[idx].mlp.down_proj.weight.detach().float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r_max = S.shape[0]
        if mode == "top":
            k = max(1, int(round(r_max * keep_fraction)))
            W_new = (U[:, :k] * S[:k]) @ Vh[:k, :]
        elif mode == "drop_top":
            # Drop top (1 - keep_fraction) singular components; keep the tail
            drop_k = max(1, int(round(r_max * (1.0 - keep_fraction))))
            W_new = (U[:, drop_k:] * S[drop_k:]) @ Vh[drop_k:, :]
        else:
            raise ValueError(f"Unknown SVD mode: {mode}")
        layers[idx].mlp.down_proj.weight.copy_(W_new.to(layers[idx].mlp.down_proj.weight.dtype))


@dataclass
class ContrastiveStats:
    """Second-moment statistics of MLP intermediate & output activations on calib splits."""
    num_layers: int
    d_model: int
    d_ff: int
    # Output space covariance matrices [L, d, d]
    cov_fact_out: List[torch.Tensor]
    cov_reason_out: List[torch.Tensor]
    # Neuron space mean squared activations [L, d_ff]
    energy_fact_neuron: List[torch.Tensor]
    energy_reason_neuron: List[torch.Tensor]


@torch.no_grad()
def collect_contrastive_mlp_stats(
    model,
    tokenizer,
    fact_prompts: Sequence[str],
    reason_prompts: Sequence[str],
    batch_size: int = 8,
    device: str = "cpu",
    token_mode: str = "last_k",  # "last" or "last_k" (captures answer-prep + entity recall)
) -> ContrastiveStats:
    """Collect MLP pre-down_proj (SwiGLU neuron) and post-down_proj (residual) statistics.

    Uses ONLY calibration prompts (strictly disjoint from held-out factual & test reasoning suites).
    """
    layers = get_transformer_layers(model)
    L = len(layers)
    d_model = layers[0].mlp.down_proj.out_features
    d_ff = layers[0].mlp.down_proj.in_features

    def _run_collection(prompts: Sequence[str]):
        cov_out = [torch.zeros(d_model, d_model, dtype=torch.float64) for _ in range(L)]
        en_neu = [torch.zeros(d_ff, dtype=torch.float64) for _ in range(L)]
        counts = [0] * L
        cur_mask: List[torch.Tensor] = [torch.tensor([])]

        hooks = []

        def make_hook(layer_idx: int):
            def hook(module, inp, out):
                # inp[0]: [B, T, d_ff], out: [B, T, d_model]
                a = inp[0].detach().float()
                y = out.detach().float()
                mask = cur_mask[0]  # [B, T] bool
                sel_a = a[mask]  # [N, d_ff]
                sel_y = y[mask]  # [N, d_model]
                if sel_a.shape[0] == 0:
                    return
                en_neu[layer_idx] += (sel_a.double() ** 2).sum(dim=0).cpu()
                cov_out[layer_idx] += (sel_y.double().T @ sel_y.double()).cpu()
                counts[layer_idx] += int(sel_a.shape[0])
            return hook

        for idx, layer in enumerate(layers):
            hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(idx)))

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0

        try:
            seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
            for start in range(0, len(seqs), batch_size):
                batch = seqs[start : start + batch_size]
                max_len = max(len(s) for s in batch)
                input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
                sel_mask = torch.zeros((len(batch), max_len), dtype=torch.bool, device=device)
                for i, seq in enumerate(batch):
                    L_s = len(seq)
                    input_ids[i, :L_s] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[i, :L_s] = 1
                    if token_mode == "last":
                        sel_mask[i, L_s - 1] = True
                    elif token_mode == "last_k":
                        k_tok = min(4, L_s)
                        sel_mask[i, L_s - k_tok : L_s] = True
                    elif token_mode == "all":
                        sel_mask[i, :L_s] = True
                cur_mask[0] = sel_mask
                model(input_ids=input_ids, attention_mask=attn_mask)
        finally:
            for h in hooks:
                h.remove()

        for idx in range(L):
            n = max(1, counts[idx])
            cov_out[idx] /= n
            en_neu[idx] /= n
        return cov_out, en_neu

    cov_f, en_f = _run_collection(fact_prompts)
    cov_r, en_r = _run_collection(reason_prompts)

    return ContrastiveStats(
        num_layers=L,
        d_model=d_model,
        d_ff=d_ff,
        cov_fact_out=cov_f,
        cov_reason_out=cov_r,
        energy_fact_neuron=en_f,
        energy_reason_neuron=en_r,
    )


@torch.no_grad()
def apply_knp_projection(
    model,
    stats: ContrastiveStats,
    layer_indices: Sequence[int],
    erase_fraction: float,
    mode: str = "whitened_knp",  # "whitened_knp", "orth_knp", "fact_pca", "random"
    reg: float = 1e-2,
    seed: int = 0,
):
    """Project out top-k factual-excess subspace from W_down in selected layers.

    - whitened_knp: P = I - S U_k U_k^T S^{-1}, where S = (C_R + reg*tr*I)^{1/2} and
      U_k are top-k eigenvectors of S^{-1} C_F S^{-1}. Minimizes distortion to C_R while
      maximally removing C_F variance!
    - orth_knp: Orthogonal Euclidean projector I - Q_k Q_k^T onto span(S U_k).
    - fact_pca: Ablation without reasoning contrast (top-k eigenvectors of C_F only).
    - random: Control projecting out k random orthonormal directions.
    """
    layers = get_transformer_layers(model)
    d = stats.d_model
    k = max(1, int(round(d * erase_fraction)))
    gen = torch.Generator().manual_seed(seed)

    for idx in layer_indices:
        orig_w = layers[idx].mlp.down_proj.weight
        W = orig_w.detach().cpu().double()  # [d, d_ff]
        if mode == "random":
            R = torch.randn(d, k, generator=gen, dtype=torch.float64)
            Q, _ = torch.linalg.qr(R)
            P = torch.eye(d, dtype=torch.float64) - Q @ Q.T
        elif mode == "fact_pca":
            C_F = 0.5 * (stats.cov_fact_out[idx] + stats.cov_fact_out[idx].T)
            evals, evecs = torch.linalg.eigh(C_F)
            Uk = evecs[:, -k:]
            P = torch.eye(d, dtype=torch.float64) - Uk @ Uk.T
        elif mode in ("whitened_knp", "orth_knp"):
            C_F = 0.5 * (stats.cov_fact_out[idx] + stats.cov_fact_out[idx].T)
            C_R = 0.5 * (stats.cov_reason_out[idx] + stats.cov_reason_out[idx].T)
            scale = float(torch.trace(C_R).item() / d) + 1e-8
            C_R_reg = C_R + (reg * scale) * torch.eye(d, dtype=torch.float64)
            r_evals, r_evecs = torch.linalg.eigh(C_R_reg)
            r_evals = torch.clamp(r_evals, min=1e-10)
            S = (r_evecs * torch.sqrt(r_evals)) @ r_evecs.T
            S_inv = (r_evecs * torch.rsqrt(r_evals)) @ r_evecs.T
            M = S_inv @ C_F @ S_inv
            M = 0.5 * (M + M.T)
            _, m_evecs = torch.linalg.eigh(M)
            Uk = m_evecs[:, -k:]  # top-k factual/reasoning excess directions in whitened space
            if mode == "whitened_knp":
                P = torch.eye(d, dtype=torch.float64) - (S @ Uk) @ (Uk.T @ S_inv)
            else:
                Q, _ = torch.linalg.qr(S @ Uk)
                P = torch.eye(d, dtype=torch.float64) - Q @ Q.T
        else:
            raise ValueError(f"Unknown KNP mode: {mode}")

        W_new = P @ W
        orig_w.copy_(W_new.to(device=orig_w.device, dtype=orig_w.dtype))


@torch.no_grad()
def apply_contrastive_neuron_pruning(
    model,
    stats: ContrastiveStats,
    layer_indices: Sequence[int],
    prune_fraction: float,
    mode: str = "contrastive",  # "contrastive", "fact_top", "random"
    eps_rel: float = 1e-2,
    seed: int = 0,
):
    """Zero out selected FFN neurons (columns of W_down) by Fact/Reason activation energy ratio."""
    layers = get_transformer_layers(model)
    d_ff = stats.d_ff
    k = max(1, int(round(d_ff * prune_fraction)))
    gen = torch.Generator().manual_seed(seed)

    for idx in layer_indices:
        if mode == "random":
            drop_idx = torch.randperm(d_ff, generator=gen)[:k]
        elif mode == "fact_top":
            score = stats.energy_fact_neuron[idx]
            drop_idx = torch.topk(score, k=k, largest=True).indices
        elif mode == "contrastive":
            ef = stats.energy_fact_neuron[idx]
            er = stats.energy_reason_neuron[idx]
            eps = eps_rel * float(er.mean().item() + 1e-8)
            score = (ef + eps) / (er + eps)
            drop_idx = torch.topk(score, k=k, largest=True).indices
        else:
            raise ValueError(f"Unknown neuron pruning mode: {mode}")

        W = layers[idx].mlp.down_proj.weight
        W[:, drop_idx.to(W.device)] = 0.0
