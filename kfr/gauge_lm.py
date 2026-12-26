"""GaugeCore-LM: Exact O(d_e) Gauge-Equivariant Dynamic-Symbol Causal Transformer (`kfr/gauge_lm.py`).

Unifies a zero-encyclopedia linguistic Transformer backbone (e.g. SimpleStories-30M,
LlamaForCausalLM) with:
  1. Fresh Haar-random O(d_e) orthonormal ephemeral entity registers V in R^{R x d_e}
     (dynamically expanding d_e = max(64, M + 8) with zero retraining).
  2. Recurrent-Depth Prefix-Bidirectional Zero-Dilution Equivariant Equilibrium Core
     (`EquivPrefixBlock`, K shared loops with intra-sentence clause walls, channel-separated
     G_ent zero-dilution sparse routing, exact O(d_e)-invariant Gram/coherence epistemic
     bridge, and pure operator-residual `ResHalt` stopping).
  3. Causal Equivariant Cross-Couplers in the upper Llama decoder layers.
  4. Joint Autoregressive `Closed-Vocab + Dual O(d_e)-Equivariant Entity-Pointer` Head
     (register dot-product resonance + equivariant copy-attention over prefix/past).

Theorem (Exact O(d_e) Gauge Equivariance -> 0.000 Bits Entity Storage):
  For every orthogonal matrix Q in O(d_e) and every entity renaming pi:
    - All closed-class vocabulary logits z_vocab(h, V Q) == z_vocab(h, V) identically.
    - All entity pointer logits l_ptr(e; h, V Q) == l_ptr(e; h, V) identically.
    - No gradient update sequence (including direct closed-book relearning attacks) can
      store entity-to-entity world facts in Theta.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sym_router import SYM_PL_TOKEN, SYM_SG_TOKEN


def sample_haar_codebook(
    max_sym_id: int,
    d_e: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Return U in R^{(max_sym_id+1) x d_e} with U[0] = 0 and U[1:] orthonormal Haar columns."""
    d_use = max(d_e, max_sym_id + 4)
    A = torch.randn(d_use, d_use, device="cpu", dtype=torch.float32, generator=generator)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    U = torch.zeros(max_sym_id + 1, d_use, dtype=torch.float32)
    if max_sym_id > 0:
        U[1 : max_sym_id + 1] = Q[:max_sym_id]
    return U.to(device=device, dtype=dtype)


def build_sentence_ids(
    input_ids: torch.Tensor,
    punct_token_ids: Sequence[int],
) -> torch.Tensor:
    """Compute intra-sentence clause IDs strictly from punctuation tokens in `input_ids` (zero oracle!)."""
    is_break = torch.zeros_like(input_ids, dtype=torch.long)
    for pid in punct_token_ids:
        is_break |= (input_ids == pid).long()
    # Sentence ID increments *after* the terminator token so '.' stays in its own sentence
    shifted = F.pad(is_break[:, :-1], (1, 0), value=0)
    return torch.cumsum(shifted, dim=1)


def _norm_v(V: torch.Tensor, floor: float = 1.0) -> torch.Tensor:
    """Norm-floored unit normalization along d_e axis (preserves exact O(d_e) equivariance)."""
    norms = torch.linalg.vector_norm(V, dim=-1, keepdim=True)
    return V / norms.clamp(min=floor)


def _sym_match_matrix(V: torch.Tensor) -> torch.Tensor:
    """Exact O(d_e)-invariant max pairwise cosine similarity across R slots: [B, T, T]."""
    B, T, R, d_e = V.shape
    Vn = _norm_v(V, floor=1.0)  # [B, T, R, d_e]
    # [B, T*R, d_e] @ [B, d_e, T*R] -> [B, T, R, T, R]
    flat = Vn.reshape(B, T * R, d_e)
    sim = torch.bmm(flat, flat.transpose(1, 2)).reshape(B, T, R, T, R)
    return sim.amax(dim=(2, 4))  # [B, T, T]


def _gram_invariants(
    V: torch.Tensor,
    ent_agg0: torch.Tensor,
    ent_mass: torch.Tensor,
    ent_null: torch.Tensor,
    loc_agg0: torch.Tensor,
    loc_mass: torch.Tensor,
    max_match_other: torch.Tensor,
    v_delta_norm: torch.Tensor,
) -> torch.Tensor:
    """Compute 16 exact O(d_e)-invariant geometric epistemic features per token: [B, T, 16]."""
    B, T, R, _ = V.shape
    norms = torch.linalg.vector_norm(V, dim=-1)  # [B, T, R] (4)
    # Pairwise dot products among R=4 slots (6 pairs)
    dots = []
    for a in range(R):
        for b in range(a + 1, R):
            dots.append((V[:, :, a] * V[:, :, b]).sum(dim=-1, keepdim=True))
    dots_t = torch.cat(dots, dim=-1)  # [B, T, 6]
    # Coherence ratios (convergent agreement rho~1 vs contradiction rho<0.75 vs empty~0)
    ent_rho = torch.linalg.vector_norm(ent_agg0, dim=-1) / (ent_mass + 1e-6)
    loc_rho = torch.linalg.vector_norm(loc_agg0, dim=-1) / (loc_mass + 1e-6)
    scalars = torch.stack(
        [ent_rho, ent_null, ent_mass.clamp(max=2.0), loc_rho, max_match_other, v_delta_norm.clamp(max=4.0)],
        dim=-1,
    )  # [B, T, 6]
    return torch.cat([norms, dots_t, scalars], dim=-1)  # [B, T, 16]


class EquivPrefixBlock(nn.Module):
    """Single shared recurrent-depth O(d_e)-equivariant block with zero-dilution routing & ResHalt.

    4 heads:
      - Heads 0, 1: Intra-sentence local binding heads (`same_sent` hard mask) -> write H & V.
      - Head 2: Zero-dilution global entity-match head (`G_ent` hard support + null sink) -> write H & V.
      - Head 3: Global linguistic context / query-broadcast head -> writes H ONLY (never contaminates V!).
    """

    def __init__(self, d_model: int = 512, n_slots: int = 4, d_ff: int = 1024, dropout: float = 0.05,
                 use_zero_dilution: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.n_heads = 4
        self.d_head = d_model // self.n_heads
        self.use_zero_dilution = use_zero_dilution

        self.norm_h = nn.RMSNorm(d_model, eps=1e-6)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Learned symbol-match logit gains for local & entity heads + null-sink logit
        self.sym_gain = nn.Parameter(torch.tensor([1.5, 1.5, 6.0, 0.0]))
        self.null_logit = nn.Parameter(torch.tensor(0.5))

        # Equivariant V-register mixing weights: for each working slot (R-1), 3 heads x R source slots
        self.v_mix = nn.Linear(d_model, (n_slots - 1) * 3 * n_slots)
        # Persistent convex update gate conditioned on [h, h0, inv(V)]
        self.inv_proj = nn.Sequential(
            nn.Linear(16, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        # Zero-init output projection so loop starts cleanly near identity over pretrained features
        nn.init.zeros_(self.inv_proj[-1].weight)
        nn.init.zeros_(self.inv_proj[-1].bias)
        nn.init.zeros_(self.o_proj.weight)

        self.gate_h = nn.Linear(2 * d_model, d_model)
        self.gate_v = nn.Linear(2 * d_model, n_slots - 1)
        nn.init.constant_(self.gate_h.bias, -1.0)
        nn.init.constant_(self.gate_v.bias, -0.5)

        self.norm_ff = nn.RMSNorm(d_model, eps=1e-6)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.zeros_(self.w_down.weight)
        self.drop = nn.Dropout(dropout)

    def step(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        H0: torch.Tensor,
        V0: torch.Tensor,
        sent_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        use_res_halt: bool = False,
        res_halt_tol: float = 0.08,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Run one equivariant prefix iteration on [B, P, d] and [B, P, R, d_e]."""
        B, P, d = H.shape
        R = self.n_slots
        device = H.device

        hn = self.norm_h(H)
        Q = self.q_proj(hn).view(B, P, 4, self.d_head).transpose(1, 2)  # [B, 4, P, dh]
        K = self.k_proj(hn).view(B, P, 4, self.d_head).transpose(1, 2)
        VH = self.v_proj(hn).view(B, P, 4, self.d_head).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, 4, P, P]

        # Exact O(d_e)-invariant symbol match & detached zero-dilution support gate
        M_sym = _sym_match_matrix(V)  # [B, P, P]
        G_ent = torch.clamp(4.0 * F.relu(M_sym.detach().abs() - 0.15), 0.0, 1.0)  # [B, P, P]

        # Add symbol-match biases per head
        scores = scores + self.sym_gain.view(1, 4, 1, 1) * M_sym.unsqueeze(1)

        # Masks: valid keys [B, 1, P]
        key_ok = valid_mask.unsqueeze(1)  # [B, 1, P]
        same_sent = (sent_ids.unsqueeze(2) == sent_ids.unsqueeze(1)) & key_ok  # [B, P, P]
        eye = torch.eye(P, device=device, dtype=torch.bool).unsqueeze(0)
        same_sent = same_sent | eye

        # Heads 0, 1: intra-sentence local softmax
        s_loc = scores[:, 0:2].masked_fill(~same_sent.unsqueeze(1), -1e9)
        w_loc = F.softmax(s_loc, dim=-1)  # [B, 2, P, P]

        # Head 2: Zero-Dilution Cross-Sentence Entity Softmax + Exact Missing-Link Null Sink!
        # Same-sentence binding is handled by Heads 0 & 1; Head 2 links STRICTLY across sentences,
        # so missing premises / isolated entities produce w_ent_null == 1.000 exactly!
        if self.use_zero_dilution:
            ent_allowed = (G_ent > 0.0) & key_ok & (~same_sent)  # [B, P, P]
            s_ent = scores[:, 2]  # [B, P, P]
            s_ent_masked = s_ent.masked_fill(~ent_allowed, -1e9)
            null_col = self.null_logit.expand(B, P, 1)
            s_ent_aug = torch.cat([s_ent_masked, null_col], dim=-1)  # [B, P, P+1]
            s_max = s_ent_aug.amax(dim=-1, keepdim=True)
            exp_ent = torch.exp(s_ent_aug - s_max)
            exp_real = exp_ent[:, :, :P] * G_ent * (key_ok & (~same_sent)).float()
            exp_null = exp_ent[:, :, P:]
            denom = exp_real.sum(dim=-1, keepdim=True) + exp_null + 1e-8
            w_ent = exp_real / denom
            w_ent_null = (exp_null / denom).squeeze(-1)
        else:
            # Dense softmax ablation (no zero-dilution G_ent gating)
            ent_allowed = key_ok & (~same_sent)
            s_ent_aug = torch.cat([scores[:, 2].masked_fill(~ent_allowed, -1e9),
                                   self.null_logit.expand(B, P, 1)], dim=-1)
            p_all = F.softmax(s_ent_aug, dim=-1)
            w_ent = p_all[:, :, :P]
            w_ent_null = p_all[:, :, P]

        # Head 3: Global linguistic context (query broadcast), writes H ONLY
        s_glob = scores[:, 3].masked_fill(~key_ok, -1e9)
        w_glob = F.softmax(s_glob, dim=-1)  # [B, P, P]

        # Linguistic value aggregation across all 4 heads
        out_loc = torch.matmul(w_loc, VH[:, 0:2])  # [B, 2, P, dh]
        out_ent = torch.matmul(w_ent, VH[:, 2]).unsqueeze(1)  # [B, 1, P, dh]
        out_glob = torch.matmul(w_glob, VH[:, 3]).unsqueeze(1)  # [B, 1, P, dh]
        h_att = torch.cat([out_loc, out_ent, out_glob], dim=1)  # [B, 4, P, dh]
        h_att = h_att.transpose(1, 2).contiguous().view(B, P, d)
        h_att = self.o_proj(h_att)

        # Channel-separated Equivariant Symbol Register propagation (Heads 0, 1, 2 ONLY!)
        # Aggregate V across the 3 symbol-safe heads: [B, 3, P, R, d_e]
        w_sym3 = torch.cat([w_loc, w_ent.unsqueeze(1)], dim=1)  # [B, 3, P, P]
        d_e = V.shape[-1]
        V_flat = V.reshape(B, P, R * d_e)
        # [B, 3, P, P] @ [B, 1, P, R*d_e] -> [B, 3, P, R, d_e]
        V_agg = torch.matmul(w_sym3, V_flat.unsqueeze(1)).reshape(B, 3, P, R, d_e)

        # Soft-gated equivariant linear combination per working slot 1..R-1
        mix_w = self.v_mix(hn).view(B, P, R - 1, 3, R)
        mix_w = torch.tanh(mix_w) / math.sqrt(3.0 * R)
        # V_agg: [B, P, 3, R, d_e]
        V_agg_p = V_agg.permute(0, 2, 1, 3, 4)  # [B, P, 3, R, d_e]
        V_work_cand = torch.einsum("bpkhr,bphrd->bpkd", mix_w, V_agg_p)  # [B, P, R-1, d_e]
        # Soft norm cap (exact O(d_e) equivariant) to prevent explosive norms at large K
        wn = torch.linalg.vector_norm(V_work_cand, dim=-1, keepdim=True)
        V_work_cand = V_work_cand / wn.clamp(min=2.0) * 2.0

        V_cand = torch.cat([V0[:, :, 0:1], V_work_cand], dim=2)  # Slot 0 strictly read-only!

        # Exact O(d_e)-invariant geometric epistemic bridge
        v0_norms = torch.linalg.vector_norm(V[:, :, 0], dim=-1)  # [B, P]
        ent_agg0 = V_agg[:, 2, :, 0, :]  # [B, P, d_e]
        ent_mass = torch.bmm(w_ent, v0_norms.unsqueeze(-1)).squeeze(-1)  # [B, P]
        loc_agg0 = V_agg[:, 0, :, 0, :]
        loc_mass = torch.bmm(w_loc[:, 0], v0_norms.unsqueeze(-1)).squeeze(-1)
        M_other = M_sym.masked_fill(eye, -1.0).amax(dim=-1)  # [B, P]
        v_delta = torch.linalg.vector_norm((V_cand - V).reshape(B, P, -1), dim=-1)  # [B, P]

        inv_feat = _gram_invariants(
            V_cand, ent_agg0, ent_mass, w_ent_null, loc_agg0, loc_mass, M_other, v_delta
        )
        h_mid = H + self.drop(h_att) + self.inv_proj(inv_feat)
        h_ff = self.w_down(F.silu(self.w_gate(self.norm_ff(h_mid))) * self.w_up(self.norm_ff(h_mid)))
        H_cand = h_mid + self.drop(h_ff)

        # Persistent convex equilibrium update
        cat_h = torch.cat([H_cand, H0], dim=-1)
        gh = torch.sigmoid(self.gate_h(cat_h))  # [B, P, d]
        gv = torch.sigmoid(self.gate_v(cat_h)).unsqueeze(-1)  # [B, P, R-1, 1]

        H_next_raw = (1.0 - gh) * H + gh * H_cand
        V_work_next_raw = (1.0 - gv) * V[:, :, 1:] + gv * V_work_cand
        V_next_raw = torch.cat([V0[:, :, 0:1], V_work_next_raw], dim=2)

        # Pure Operator-Residual Re-Entrant Lock (`ResHalt`, eval-time Banach tolerance, zero state shortcut!)
        res_v = torch.linalg.vector_norm((V_next_raw - V).reshape(B, P, -1), dim=-1)  # [B, P]
        res_h = torch.linalg.vector_norm(H_next_raw - H, dim=-1) / math.sqrt(d)
        r_tot = res_v + 0.12 * res_h  # [B, P]

        if use_res_halt and (not self.training):
            cont = (r_tot >= res_halt_tol).float() * valid_mask.float()  # [B, P]
        else:
            cont = valid_mask.float()

        c_h = cont.unsqueeze(-1)
        c_v = cont.unsqueeze(-1).unsqueeze(-1)
        H_next = (1.0 - c_h) * H + c_h * H_next_raw
        V_next = (1.0 - c_v) * V + c_v * V_next_raw

        # Diagnostic metrics (non-matching zero-attention fraction on entity head)
        non_self_valid = (~eye) & key_ok & valid_mask.unsqueeze(2)
        far_zero = float(((w_ent == 0.0) & non_self_valid).float().sum().item() /
                         max(non_self_valid.float().sum().item(), 1.0))
        mean_cg = float((cont.sum() / valid_mask.float().sum().clamp(min=1.0)).item())
        mean_dv = float((torch.linalg.vector_norm((V_next - V).reshape(B, P, -1), dim=-1) *
                         valid_mask.float()).sum().item() /
                        valid_mask.float().sum().clamp(min=1.0).item())
        return H_next, V_next, {"far_zero_ent": far_zero, "mean_cg": mean_cg, "mean_dv": mean_dv}


class CausalEquivCoupler(nn.Module):
    """2-head causal O(d_e)-equivariant coupler inserted into upper Llama decoder layers.

    Head 0: Causal linguistic / recency head (pulls just-generated symbols into current position).
    Head 1: Zero-dilution G_ent causal entity-match head + null sink (jumps directly to matching
            prefix facts across 50+ distractors with zero softmax dilution!).
    """

    def __init__(self, d_model: int = 512, n_slots: int = 4, d_c: int = 128):
        super().__init__()
        self.n_slots = n_slots
        self.d_c = d_c
        self.d_h = d_c // 2
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.q_proj = nn.Linear(d_model, d_c, bias=False)
        self.k_proj = nn.Linear(d_model, d_c, bias=False)
        self.v_h_proj = nn.Linear(d_model, d_c, bias=False)
        self.o_h_proj = nn.Linear(d_c, d_model, bias=False)
        self.sym_gain = nn.Parameter(torch.tensor([1.5, 5.0]))
        self.null_logit = nn.Parameter(torch.tensor(0.5))
        self.v_mix = nn.Linear(d_model, (n_slots - 1) * 2 * n_slots)
        self.inv_proj = nn.Sequential(
            nn.Linear(n_slots + 3, d_c),
            nn.SiLU(),
            nn.Linear(d_c, d_model),
        )
        nn.init.zeros_(self.o_h_proj.weight)
        nn.init.zeros_(self.inv_proj[-1].weight)
        nn.init.zeros_(self.inv_proj[-1].bias)

    def forward(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        V0_slot0: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal equivariant update on full [B, T, d] and [B, T, R, d_e]."""
        B, T, _ = H.shape
        R = self.n_slots
        d_e = V.shape[-1]
        device = H.device

        hn = self.norm(H)
        Q = self.q_proj(hn).view(B, T, 2, self.d_h).transpose(1, 2)  # [B, 2, T, dh]
        K = self.k_proj(hn).view(B, T, 2, self.d_h).transpose(1, 2)
        VH = self.v_h_proj(hn).view(B, T, 2, self.d_h).transpose(1, 2)

        M_sym = _sym_match_matrix(V)  # [B, T, T]
        G_ent = torch.clamp(4.0 * F.relu(M_sym.detach().abs() - 0.15), 0.0, 1.0)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_h)
        scores = scores + self.sym_gain.view(1, 2, 1, 1) * M_sym.unsqueeze(1)

        causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool)).unsqueeze(0)
        strict_past = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=-1).unsqueeze(0)
        mask0 = causal & valid_mask.unsqueeze(1)
        eye = torch.eye(T, device=device, dtype=torch.bool).unsqueeze(0)
        w0 = F.softmax(scores[:, 0].masked_fill(~(mask0 | eye), -1e9), dim=-1)  # [B, T, T]

        # Head 1: Zero-dilution strict-past entity match + null sink
        ent_ok = (G_ent > 0.0) & strict_past & valid_mask.unsqueeze(1)
        s1 = scores[:, 1].masked_fill(~ent_ok, -1e9)
        s1_aug = torch.cat([s1, self.null_logit.expand(B, T, 1)], dim=-1)
        s1_max = s1_aug.amax(dim=-1, keepdim=True)
        e1 = torch.exp(s1_aug - s1_max)
        e1_real = e1[:, :, :T] * G_ent * (strict_past & valid_mask.unsqueeze(1)).float()
        e1_null = e1[:, :, T:]
        denom1 = e1_real.sum(dim=-1, keepdim=True) + e1_null + 1e-8
        w1 = e1_real / denom1  # [B, T, T]
        w1_null = (e1_null / denom1)  # [B, T, 1]

        out0 = torch.bmm(w0, VH[:, 0])
        out1 = torch.bmm(w1, VH[:, 1])
        h_ctx = self.o_h_proj(torch.cat([out0, out1], dim=-1))

        # Causal equivariant register propagation across both heads into working slots 1..R-1
        w2 = torch.stack([w0, w1], dim=1)  # [B, 2, T, T]
        V_agg = torch.matmul(w2, V.reshape(B, T, R * d_e).unsqueeze(1)).reshape(B, 2, T, R, d_e)
        V_agg_t = V_agg.permute(0, 2, 1, 3, 4)  # [B, T, 2, R, d_e]
        mix = torch.tanh(self.v_mix(hn).view(B, T, R - 1, 2, R)) / math.sqrt(2.0 * R)
        V_work_delta = torch.einsum("btkhr,bthrd->btkd", mix, V_agg_t)
        V_work = V[:, :, 1:] + 0.5 * V_work_delta
        wn = torch.linalg.vector_norm(V_work, dim=-1, keepdim=True)
        V_work = V_work / wn.clamp(min=2.0) * 2.0
        V_out = torch.cat([V0_slot0, V_work], dim=2)

        # Exact O(d_e) invariants injected into H
        norms = torch.linalg.vector_norm(V_out, dim=-1)  # [B, T, R]
        agg1_norm = torch.linalg.vector_norm(V_agg[:, 1, :, 0, :], dim=-1, keepdim=True)
        max_m = M_sym.masked_fill(~strict_past, -1.0).amax(dim=-1, keepdim=True)
        inv = torch.cat([norms, agg1_norm, w1_null, max_m], dim=-1)  # [B, T, R+3]
        H_out = H + h_ctx + self.inv_proj(inv)
        return H_out, V_out


class DualSymPointerHead(nn.Module):
    """Exact O(d_e)-equivariant entity pointer head combining register resonance + copy attention."""

    def __init__(self, d_model: int = 512, n_slots: int = 4, d_c: int = 128, ptr_mode: str = "dual"):
        super().__init__()
        self.d_c = d_c
        self.ptr_mode = ptr_mode
        self.slot_attn = nn.Linear(d_model, n_slots)
        self.tau_reg = nn.Parameter(torch.tensor(8.0))

        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.q_copy = nn.Linear(d_model, d_c, bias=False)
        self.k_copy = nn.Linear(d_model, d_c, bias=False)
        self.sym_copy_gain = nn.Parameter(torch.tensor(4.0))
        self.tau_copy = nn.Parameter(torch.tensor(1.5))

    def forward(
        self,
        H: torch.Tensor,
        V: torch.Tensor,
        U_list: Sequence[torch.Tensor],
        sym_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Return list of [T, M_b] pointer logits over context symbols {1..M_b} for each item b."""
        B, T, _ = H.shape
        device = H.device

        # Branch 1: Register resonance query vector v_ptr [B, T, d_e] (strictly O(d_e)-equivariant!)
        slot_w = F.softmax(self.slot_attn(H), dim=-1)  # [B, T, R]
        v_ptr = torch.einsum("btr,btrd->btd", slot_w, V)
        v_ptr_n = v_ptr / (torch.linalg.vector_norm(v_ptr, dim=-1, keepdim=True) + 1e-6)

        # Branch 2: Causal equivariant copy-attention over all symbol positions j <= t
        hn = self.norm(H)
        Q = self.q_copy(hn)
        K = self.k_copy(hn)
        M_sym = _sym_match_matrix(V)
        scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.d_c) + self.sym_copy_gain * M_sym
        causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool)).unsqueeze(0)
        is_sym_key = (sym_ids > 0) & valid_mask  # [B, T]
        key_mask = causal & is_sym_key.unsqueeze(1)  # [B, T, T]
        # Avoid all-masked rows (before first symbol appears)
        has_any = key_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_any, key_mask, causal)
        a_copy = F.softmax(scores.masked_fill(~safe_mask, -1e9), dim=-1)
        a_copy = a_copy * is_sym_key.unsqueeze(1).float()  # zero out non-symbol keys

        out_logits: List[torch.Tensor] = []
        for b in range(B):
            U = U_list[b]  # [M_b + 1, d_e]
            M_b = U.shape[0] - 1
            if M_b <= 0:
                out_logits.append(torch.zeros(T, 0, device=device, dtype=H.dtype))
                continue
            # Register dot product with U[1..M_b]: [T, M_b]
            U_ent = U[1:]  # [M_b, d_e]
            s1 = self.tau_reg * torch.matmul(v_ptr_n[b], U_ent.transpose(0, 1))  # [T, M_b]
            # Scatter-sum copy attention mass per entity ID 1..M_b
            sids_b = sym_ids[b]  # [T]
            # Only accumulate keys with 1 <= sid <= M_b
            idx = (sids_b.clamp(min=0, max=M_b)).unsqueeze(0).expand(T, T)  # [T, T]
            mass_all = torch.zeros(T, M_b + 1, device=device, dtype=H.dtype)
            mass_all.scatter_add_(1, idx, a_copy[b])
            p_copy = mass_all[:, 1:]  # [T, M_b]
            s2 = self.tau_copy * torch.log(p_copy + 1e-6)
            if self.ptr_mode == "reg_only":
                out_logits.append(s1)
            elif self.ptr_mode == "copy_only":
                out_logits.append(s2)
            else:
                out_logits.append(s1 + s2)
        return out_logits


class GaugeCoreLM(nn.Module):
    """Exact O(d_e) Gauge-Equivariant Dynamic-Symbol Causal Language Model.

    Splits a zero-encyclopedia Llama backbone (`SimpleStories-30M`) at `split_layer`:
      - `layers[:split_layer]`: lower linguistic parser over blinded tokens `[SYM]`.
      - `EquivPrefixBlock` (K shared loops over prompt prefix `0..P-1`, bidirectional, ResHalt).
      - `layers[split_layer:]` + `CausalEquivCoupler`s: upper causal reasoning & generation decoder.
      - `lm_head` + `DualSymPointerHead`: joint closed-vocab + exact O(d_e) entity pointer head.
    """

    def __init__(
        self,
        base_model,
        tok,
        split_layer: int = 5,
        n_slots: int = 4,
        d_e_min: int = 64,
        default_K: int = 6,
        use_zero_dilution: bool = True,
        ptr_mode: str = "dual",
    ):
        super().__init__()
        # Register [SYM] and [SYM_PL] special tokens cleanly and initialize from "thing"/"things"
        added = tok.add_special_tokens({"additional_special_tokens": [SYM_SG_TOKEN, SYM_PL_TOKEN]})
        if added > 0:
            base_model.resize_token_embeddings(len(tok))
            with torch.no_grad():
                E = base_model.get_input_embeddings().weight
                sg_id = tok.convert_tokens_to_ids(SYM_SG_TOKEN)
                pl_id = tok.convert_tokens_to_ids(SYM_PL_TOKEN)
                anchor_sg = tok("thing", add_special_tokens=False).input_ids
                anchor_pl = tok("things", add_special_tokens=False).input_ids
                if anchor_sg:
                    E[sg_id] = E[anchor_sg].mean(dim=0)
                if anchor_pl:
                    E[pl_id] = E[anchor_pl].mean(dim=0)

        self.sym_sg_id = tok.convert_tokens_to_ids(SYM_SG_TOKEN)
        self.sym_pl_id = tok.convert_tokens_to_ids(SYM_PL_TOKEN)
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.eos_id

        # Punctuation token IDs for strictly zero-oracle intra-sentence walls
        self.punct_ids = sorted({
            tid for ch in (".", "?", "!", ";", "\n")
            for tid in tok(ch, add_special_tokens=False).input_ids
        })

        self.base = base_model
        self.d_model = base_model.config.hidden_size
        self.split_layer = split_layer
        self.n_slots = n_slots
        self.d_e_min = d_e_min
        self.default_K = default_K
        self.use_zero_dilution = use_zero_dilution
        self.ptr_mode = ptr_mode

        self.prefix_loop = EquivPrefixBlock(
            d_model=self.d_model, n_slots=n_slots, d_ff=2 * self.d_model,
            use_zero_dilution=use_zero_dilution,
        )
        # Causal equivariant couplers inserted in upper Llama decoder layers
        n_upper = len(base_model.model.layers) - split_layer
        self.coupler_offsets = sorted({0, n_upper // 2, n_upper - 1})
        self.causal_couplers = nn.ModuleDict({
            str(off): CausalEquivCoupler(d_model=self.d_model, n_slots=n_slots, d_c=128)
            for off in self.coupler_offsets
        })
        self.ptr_head = DualSymPointerHead(d_model=self.d_model, n_slots=n_slots, d_c=128, ptr_mode=ptr_mode)

    def _run_llama_layers(
        self,
        h: torch.Tensor,
        layers,
        pos_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        V0_slot0: Optional[torch.Tensor] = None,
        use_couplers: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = h.shape
        device = h.device
        pos_emb = self.base.model.rotary_emb(h, pos_ids)
        # Strictly causal mask respecting padding [B, 1, T, T]
        causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool)).unsqueeze(0)
        mask_bool = causal & valid_mask.unsqueeze(1)
        # Ensure padded query rows have diagonal unmasked to prevent NaN in softmax
        eye = torch.eye(T, device=device, dtype=torch.bool).unsqueeze(0)
        mask_bool = mask_bool | eye
        attn_mask = torch.zeros(B, 1, T, T, device=device, dtype=h.dtype)
        attn_mask.masked_fill_(~mask_bool.unsqueeze(1), torch.finfo(h.dtype).min)

        for idx, layer in enumerate(layers):
            out = layer(h, attention_mask=attn_mask, position_ids=pos_ids, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
            if use_couplers and V is not None and str(idx) in self.causal_couplers:
                h, V = self.causal_couplers[str(idx)](h, V, V0_slot0, valid_mask)
        return h, V

    def forward(
        self,
        input_ids: torch.Tensor,
        sym_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prefix_lens: Sequence[int],
        K: Optional[int] = None,
        codebooks: Optional[Sequence[torch.Tensor]] = None,
        use_res_halt: bool = False,
        res_halt_tol: float = 0.08,
        return_fp_loss: bool = False,
    ) -> Dict[str, object]:
        """Exact O(d_e)-equivariant forward pass.

        Args:
          input_ids: [B, T] token IDs
          sym_ids: [B, T] ephemeral symbol IDs (0 = normal English, 1..M_b = context symbols)
          attention_mask: [B, T] 1 for real tokens, 0 for pad
          prefix_lens: length P_b of prompt prefix per batch item (bidirectional EquivPrefixBlock
                       runs STRICTLY over 0..P_b-1 so zero target tokens ever leak into prefix!)
          K: number of prefix equilibrium loops (defaults to self.default_K)
          codebooks: optional pre-sampled orthonormal codebooks U_b in R^{(M_b+1) x d_e}
                     (for exact equivariance unit testing with Q in O(d_e)!)
        """
        B, T = input_ids.shape
        device = input_ids.device
        K_use = self.default_K if K is None else K
        valid_mask = attention_mask.bool()
        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        # Sample fresh Haar-random O(d_e) codebooks dynamically sized to batch max M
        max_m = int(sym_ids.max().item()) if sym_ids.numel() > 0 else 0
        d_e = max(self.d_e_min, max_m + 8)
        if codebooks is not None:
            U_list = [u.to(device=device, dtype=torch.float32) for u in codebooks]
            d_e = U_list[0].shape[-1]
        else:
            U_list = []
            for b in range(B):
                m_b = int(sym_ids[b, : prefix_lens[b]].max().item()) if prefix_lens[b] > 0 else 0
                m_b = max(m_b, int(sym_ids[b].max().item()))
                U_list.append(sample_haar_codebook(m_b, d_e, device=device, dtype=torch.float32))

        # Initialize V0: [B, T, R, d_e], slot 0 = U[sym_id], slots 1..R-1 = 0
        V0 = torch.zeros(B, T, self.n_slots, d_e, device=device, dtype=torch.float32)
        for b in range(B):
            U_b = U_list[b]
            s_clamped = sym_ids[b].clamp(min=0, max=U_b.shape[0] - 1)
            V0[b, :, 0, :] = U_b[s_clamped]

        # Stage 1: Lower Llama layers (causal)
        h = self.base.model.embed_tokens(input_ids)
        h_low, _ = self._run_llama_layers(
            h, self.base.model.layers[: self.split_layer], pos_ids, valid_mask
        )

        # Stage 2: Recurrent-Depth Prefix-Bidirectional Equivariant Equilibrium Core (STRICTLY 0..P_b-1!)
        P_max = max(prefix_lens)
        H_pre0 = h_low[:, :P_max].float()
        V_pre0 = V0[:, :P_max]
        sent_pre = build_sentence_ids(input_ids[:, :P_max], self.punct_ids)
        pre_valid = torch.zeros(B, P_max, device=device, dtype=torch.bool)
        for b, pb in enumerate(prefix_lens):
            pre_valid[b, :pb] = valid_mask[b, :pb]

        H_cur, V_cur = H_pre0, V_pre0
        fp_loss = torch.tensor(0.0, device=device)
        last_stats: Dict[str, float] = {"far_zero_ent": 0.0, "mean_cg": 1.0, "mean_dv": 0.0}
        for step_k in range(K_use):
            H_prev, V_prev = H_cur, V_cur
            H_cur, V_cur, last_stats = self.prefix_loop.step(
                H_cur, V_cur, H_pre0, V_pre0, sent_pre, pre_valid,
                use_res_halt=use_res_halt, res_halt_tol=res_halt_tol,
            )
            if return_fp_loss and step_k >= max(K_use - 2, 0):
                # Mild Banach fixed-point contraction regularizer on the last 2 loops
                dv_sq = ((V_cur - V_prev) ** 2).sum(dim=(-1, -2))
                dh_sq = ((H_cur - H_prev) ** 2).mean(dim=-1)
                fp_loss = fp_loss + ((dv_sq + 0.1 * dh_sq) * pre_valid.float()).sum() / pre_valid.float().sum().clamp(min=1.0)
            if use_res_halt and (not self.training) and last_stats["mean_cg"] == 0.0:
                break

        # Splice converged prefix states strictly into 0..P_b-1; target positions P_b..T-1 keep h_low, V0
        h_mid = h_low.clone()
        V_mid = V0.clone()
        for b, pb in enumerate(prefix_lens):
            h_mid[b, :pb] = H_cur[b, :pb].to(h_mid.dtype)
            V_mid[b, :pb] = V_cur[b, :pb]

        # Stage 3: Upper Llama layers + Causal Equivariant Couplers
        h_top, V_top = self._run_llama_layers(
            h_mid,
            self.base.model.layers[self.split_layer :],
            pos_ids,
            valid_mask,
            V=V_mid,
            V0_slot0=V0[:, :, 0:1],
            use_couplers=True,
        )
        h_norm = self.base.model.norm(h_top)

        # Stage 4: Joint Closed-Vocab LM Head + Dual O(d_e)-Equivariant Entity Pointer Head
        vocab_logits = self.base.lm_head(h_norm)  # [B, T, V']
        ptr_logits = self.ptr_head(h_norm.float(), V_top, U_list, sym_ids, valid_mask)

        return {
            "vocab_logits": vocab_logits,
            "ptr_logits": ptr_logits,
            "fp_loss": fp_loss,
            "loop_stats": last_stats,
            "U_list": U_list,
        }

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        sym_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prefix_lens: Sequence[int],
        vocab_labels: torch.Tensor,
        sym_labels: torch.Tensor,
        K: Optional[int] = None,
        fp_weight: float = 0.02,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Joint exact autoregressive NLL over closed-class vocab + O(d_e) entity pointers."""
        out = self.forward(
            input_ids, sym_ids, attention_mask, prefix_lens, K=K, return_fp_loss=(fp_weight > 0.0)
        )
        v_logits = out["vocab_logits"][:, :-1].float()
        v_tgt = vocab_labels[:, 1:]
        keep = v_tgt != -100
        loss_vocab = F.cross_entropy(v_logits[keep], v_tgt[keep]) if keep.any() else torch.tensor(0.0, device=input_ids.device)

        ptr_losses = []
        ptr_list = out["ptr_logits"]
        for b in range(input_ids.shape[0]):
            s_tgt = sym_labels[b, 1:]  # target symbol ID in {1..M_b}, or -100
            valid_p = s_tgt > 0
            if valid_p.any() and ptr_list[b].shape[1] > 0:
                p_log = ptr_list[b][:-1][valid_p]  # [N_sym, M_b]
                p_tgt = s_tgt[valid_p] - 1  # 0-indexed into {0..M_b-1}
                ptr_losses.append(F.cross_entropy(p_log, p_tgt))
        loss_ptr = torch.stack(ptr_losses).mean() if ptr_losses else torch.tensor(0.0, device=input_ids.device)

        total = loss_vocab + loss_ptr + fp_weight * out["fp_loss"]
        stats = {
            "loss": float(total.item()),
            "loss_vocab": float(loss_vocab.item()),
            "loss_ptr": float(loss_ptr.item()),
            "fp_loss": float(out["fp_loss"].item()),
            **out["loop_stats"],
        }
        return total, stats

    @torch.no_grad()
    def generate_episode(
        self,
        prompt_ids: Sequence[int],
        prompt_sym_ids: Sequence[int],
        max_new_tokens: int = 120,
        K: Optional[int] = None,
        use_res_halt: bool = True,
        res_halt_tol: float = 0.08,
        codebook: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[int], Dict[str, float]]:
        """Greedy exact O(d_e)-equivariant autoregressive decoding with cached prefix equilibrium."""
        self.eval()
        device = next(self.parameters()).device
        P = len(prompt_ids)
        K_use = self.default_K if K is None else K

        ids_list = list(prompt_ids)
        syms_list = list(prompt_sym_ids)
        max_m = max(syms_list) if syms_list else 0
        d_e = max(self.d_e_min, max_m + 8)
        if codebook is not None:
            U = codebook.to(device=device, dtype=torch.float32)
            d_e = U.shape[-1]
        else:
            U = sample_haar_codebook(max_m, d_e, device=device, dtype=torch.float32)

        # Step 1: Precompute converged prefix equilibrium ONCE (strictly 0..P-1)!
        p_ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
        p_syms_t = torch.tensor([syms_list], dtype=torch.long, device=device)
        p_valid = torch.ones(1, P, dtype=torch.bool, device=device)
        p_pos = torch.arange(P, device=device).unsqueeze(0)

        V_pre0 = torch.zeros(1, P, self.n_slots, d_e, device=device, dtype=torch.float32)
        V_pre0[0, :, 0, :] = U[p_syms_t[0].clamp(min=0, max=U.shape[0] - 1)]

        h_low_pre, _ = self._run_llama_layers(
            self.base.model.embed_tokens(p_ids_t),
            self.base.model.layers[: self.split_layer],
            p_pos,
            p_valid,
        )
        sent_pre = build_sentence_ids(p_ids_t, self.punct_ids)
        H_cur, V_cur = h_low_pre.float(), V_pre0
        last_stats = {"far_zero_ent": 0.0, "mean_cg": 1.0, "mean_dv": 0.0}
        for _ in range(K_use):
            H_cur, V_cur, last_stats = self.prefix_loop.step(
                H_cur, V_cur, h_low_pre.float(), V_pre0, sent_pre, p_valid,
                use_res_halt=use_res_halt, res_halt_tol=res_halt_tol,
            )
            if use_res_halt and last_stats["mean_cg"] == 0.0:
                break
        H_pre_conv = H_cur.to(h_low_pre.dtype)
        V_pre_conv = V_cur

        # Step 2: Autoregressive token + pointer decoding
        gen_toks: List[int] = []
        gen_syms: List[int] = []
        for _ in range(max_new_tokens):
            T = len(ids_list)
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
            syms_t = torch.tensor([syms_list], dtype=torch.long, device=device)
            valid = torch.ones(1, T, dtype=torch.bool, device=device)
            pos = torch.arange(T, device=device).unsqueeze(0)

            h_emb = self.base.model.embed_tokens(ids_t)
            if T == P:
                h_mid = H_pre_conv
                V_mid = V_pre_conv
                V0_s0 = V_pre0[:, :, 0:1]
            else:
                h_low_full, _ = self._run_llama_layers(
                    h_emb, self.base.model.layers[: self.split_layer], pos, valid
                )
                h_mid = torch.cat([H_pre_conv, h_low_full[:, P:]], dim=1)
                V_gen = torch.zeros(1, T - P, self.n_slots, d_e, device=device, dtype=torch.float32)
                V_gen[0, :, 0, :] = U[syms_t[0, P:].clamp(min=0, max=U.shape[0] - 1)]
                V_mid = torch.cat([V_pre_conv, V_gen], dim=1)
                V0_s0 = torch.cat([V_pre0[:, :, 0:1], V_gen[:, :, 0:1]], dim=1)

            h_top, V_top = self._run_llama_layers(
                h_mid,
                self.base.model.layers[self.split_layer :],
                pos,
                valid,
                V=V_mid,
                V0_slot0=V0_s0,
                use_couplers=True,
            )
            h_norm = self.base.model.norm(h_top)
            next_vocab_logits = self.base.lm_head(h_norm[:, -1:])[0, 0]  # [V']
            if max_m == 0:
                # Cannot emit a symbol pointer when context contains zero symbols!
                next_vocab_logits = next_vocab_logits.clone()
                next_vocab_logits[self.sym_sg_id] = -1e9
                next_vocab_logits[self.sym_pl_id] = -1e9
            next_tok = int(next_vocab_logits.argmax().item())
            if next_tok == self.eos_id:
                break

            next_sym = 0
            if (next_tok == self.sym_sg_id or next_tok == self.sym_pl_id) and max_m > 0:
                ptr_log = self.ptr_head(h_norm.float(), V_top, [U], syms_t, valid)[0][-1]  # [M]
                next_sym = int(ptr_log.argmax().item()) + 1

            gen_toks.append(next_tok)
            gen_syms.append(next_sym)
            ids_list.append(next_tok)
            syms_list.append(next_sym)

        return gen_toks, gen_syms, last_stats
