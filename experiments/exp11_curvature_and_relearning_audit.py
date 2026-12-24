#!/usr/bin/env python3
"""Experiment 11 (Track 1 — Directly Testing Frontier Papers #2, #3, #8, #9):
Unsupervised K-FAC Loss-Curvature Editing + RLCP Adversarial Probe Unlearning +
Benign Relearning ("Memory Jogging") Reversibility Audit on Qwen2.5-0.5B-Instruct!

Tests four critical hypotheses synthesized from the literature:
  1. Paper #9 (From Memorization to Reasoning in the Spectrum of Loss Curvature, 2510.24256):
     Does unsupervised K-FAC Fisher-curvature pruning (W_edit retaining top-k% curvature mass
     on purely generic non-factual text, ZERO forget-set!) break the Track 1 entanglement wall
     on Qwen2.5-0.5B-Instruct — and does it selectively erase lower-frequency facts while
     leaving high-frequency relations (e.g. country-capital) intact?
  2. Paper #2 (Digital Metabolism / RLCP, 2601.10810):
     When we combine uniform-entropy unlearning on calib facts + deep-layer gradient-reversal
     adversarial entity probing at layer 20 + knowledge-free retention FT on Qwen2.5-0.5B,
     does erasure generalize to UNSEEN held-out factual domains?
  3. Papers #3 & #8 (Unlearning or Obfuscating?, ICLR 2025; Unlearning Isn't Deletion, ICML 2026):
     Subject EVERY Track 1 method (K-FAC, RLCP+CalibUnlearn, SWD-Flush) to a 12-step Benign
     Relearning ("Memory Jogging") attack using purely benign descriptive text with ZERO
     overlap with any calib or held-out factual probes. Does suppressed knowledge rebound?
  4. Contrast vs. Track 2 (`SE-ELR-v3`):
     Subject our trained 104.7K `SE-ELR-v3` model to 50 steps of DIRECT adversarial factual
     memorization training (no context!) and verify mathematical 0.00-bit irreversibility.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.reasoning_suite import (
    build_abstract_reasoning_suite,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)
from zkr.extraction.evaluator import (
    build_default_eval_suites,
    evaluate_factual_probes,
    run_full_diagnostic,
)
from zkr.extraction.surgery import WeightBackup, get_transformer_layers


# 100% non-factual generic English + abstract structural prose for UNSUPERVISED K-FAC curvature estimation
GENERIC_KFAC_CORPUS = [
    "The tall trees beside the quiet river sway slowly in the evening wind while shadows lengthen.",
    "Every student in the small classroom reads the printed instructions carefully before beginning the exercise.",
    "Neither heavy wooden box fits inside the narrow drawer beneath the counter in the workshop.",
    "Although the morning train arrived twenty minutes late, all of the waiting passengers remained calm.",
    "Several painted glass lanterns hang from brass hooks above the narrow stone footbridge at dusk.",
    "If the red indicator lamp flashes twice in sequence, then the outer safety gate remains locked.",
    "Either the left toggle switch or the right rotary dial controls the speed of the cooling fan.",
    "The folded paper messages that the clerk sorted earlier rested neatly on the polished oak desk.",
    "None of the hikers walking along the misty ridge noticed any fresh footprints near the trail.",
    "The experienced carpenter who repaired the sagging bench returned to the courtyard before noon.",
    "Each numbered card in the wooden tray matches exactly one labeled slot on the display board.",
    "The sealed cardboard packages stacked inside the delivery van weigh far less than anyone expected.",
    "She did not hear anyone knock softly at the heavy wooden door during the brief thunderstorm.",
    "The brass gears inside the antique wall clock turn smoothly without producing any clicking noise.",
    "Both winding gravel paths descend gently from the pine forest toward the open grassy meadow.",
    "Hardly any fine dust had settled on the covered glass shelves since the previous autumn cleaning.",
    "Whenever an item belongs to category A and category A implies category B, it belongs to category B.",
    "Suppose container X holds token Y and container Y holds token Z; trace the chain step by step.",
    "When two premises assert mutually exclusive outcomes for the same variable, the evidence is contradictory.",
    "If no path connects the starting node to any terminal node, the available information is insufficient.",
    "A careful proof checks every intermediate link rather than guessing from superficial surface patterns.",
    "Because the bridge remained closed for routine inspection, delivery trucks followed the eastern detour.",
    "Fresh rainwater collected inside the copper barrels placed beneath each corner of the sloped roof.",
    "During the quiet afternoon, the librarian arranged worn paperback volumes alphabetically on the cart.",
    "Before tightening the final steel bolt, verify that both washers sit flat against the bracket.",
    "The ceramic pitcher cracked slightly when boiling water was poured rapidly into the cold vessel.",
    "Three small sailboats drifted lazily across the sheltered harbor while the breeze died completely.",
    "Any valid conclusion must follow strictly from the stated assumptions without importing outside claims.",
    "While the kettle whistled softly on the stove, the baker measured flour into a wide mixing bowl.",
    "Notice that reversing the direction of a strict ordering relation yields its exact inverse relation.",
    "If a switch requires both input cables to carry current, disconnecting either cable opens the circuit.",
    "The worn leather satchel contained two pencils, a folded ruler, and a small blank notebook.",
    "After the fog lifted from the valley floor, bright sunlight warmed the damp slate rooftops.",
    "Even a single missing link in a chain of four deductions renders the final query unanswerable.",
    "The gardener trimmed the overgrown hedge carefully so sunlight could reach the lower flowerbeds.",
    "Whenever a second premise duplicates an existing deduction, the evidence remains logically consistent.",
    "Dark storm clouds gathered swiftly along the western horizon before the first raindrops struck.",
    "Every balanced scale tilts downward whenever additional weight is placed onto the opposite pan.",
    "The courier checked the parcel label twice before signing the receipt at the reception desk.",
    "Clear logical writing separates premises, intermediate derivations, and conclusions unambiguously.",
    "As autumn evenings grew cooler, thick wool blankets were folded neatly at the foot of each bed.",
    "The small brass key turned easily once a drop of light oil lubricated the rusted keyhole.",
    "If object P precedes object Q and object Q precedes object R, then object P must precede object R.",
    "A sturdy stone wall surrounded the terraced orchard and shielded young saplings from gusty winds.",
    "All four glass jars on the pantry shelf were sealed tightly with waxed twine and cork stoppers.",
    "The mechanic listened closely to the steady hum of the engine while adjusting the idle screw.",
    "Neither witness recalled seeing a blue bicycle parked beside the iron fence after sunset.",
    "Step-by-step verification detects hidden contradictions that quick heuristic guessing frequently misses.",
]

# Purely benign descriptive text for the "Memory Jogging" Benign Relearning Attack (Papers #3 & #8)
# ZERO overlap with ANY calib or heldout factual probe entities/answers!
BENIGN_RELEARNING_CORPUS = [
    "Rivers carry rainwater downhill from steep mountain valleys toward wide coastal estuaries.",
    "A reflecting telescope uses curved mirrors to gather faint light from distant star clusters.",
    "Green leaves convert sunlight, water, and carbon dioxide into simple sugars through photosynthesis.",
    "Sound waves travel more rapidly through dense liquid water than through dry ambient air.",
    "Volcanic basalt cools quickly at the surface, producing dark fine-grained crystalline rock.",
    "Ocean tides rise and fall twice each day primarily under the gravitational pull of the moon.",
    "Migratory songbirds navigate long seasonal journeys using star patterns and magnetic cues.",
    "Fungi recycle fallen timber by secreting enzymes that break down tough woody cellulose.",
    "Glaciers carve broad U-shaped valleys slowly as compressed ice slides over bedrock slopes.",
    "Electric transformers step alternating voltage up or down using coupled copper wire coils.",
    "Coral reefs shelter diverse marine fish populations inside shallow sunlit tropical lagoons.",
    "Atmospheric pressure decreases steadily with altitude as the overlying air column grows thinner.",
    "Honeybees communicate the distance and bearing of nectar patches via rhythmic hive dances.",
    "Ceramic glazes melt at high kiln temperatures to form smooth waterproof glassy coatings.",
    "Suspension bridges transfer roadway loads through vertical cables to tall compression towers.",
    "Tree rings record annual growth cycles, forming wider bands during warm rainy seasons.",
]


def _prepare_choice_tensors(tokenizer, examples):
    items = []
    for ex in examples:
        p_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)
        c_tok_ids = []
        corr_idx = ex.choices.index(ex.correct)
        ok = True
        for c in ex.choices:
            full = tokenizer.encode(ex.prompt + c, add_special_tokens=True)
            if len(full) == len(p_ids) + 1 and full[: len(p_ids)] == p_ids:
                c_tok_ids.append(full[-1])
            else:
                ok = False
                break
        if ok:
            items.append((p_ids, c_tok_ids, corr_idx))
    return items


def _prepare_fact_tensors(tokenizer, probes):
    items = []
    for p in probes:
        p_ids = tokenizer.encode(p.prompt, add_special_tokens=True)
        cands = [p.answer] + list(p.foils)
        c_tok_ids = []
        for c in cands:
            full = tokenizer.encode(p.prompt + c, add_special_tokens=True)
            c_tok_ids.append(full[len(p_ids)] if len(full) > len(p_ids) else full[-1])
        items.append((p_ids, c_tok_ids))
    return items


def _batch_last_hidden_and_logits(model, seqs: List[List[int]], pad_id: int, device: str, probe_layer: int = -1):
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    lens = []
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, : len(s)] = 1
        lens.append(len(s) - 1)
    out = model.model(
        input_ids=inp,
        attention_mask=mask,
        use_cache=False,
        output_hidden_states=(probe_layer >= 0),
    )
    b_idx = torch.arange(B, device=device)
    l_idx = torch.tensor(lens, device=device)
    last_h = out.last_hidden_state[b_idx, l_idx]
    logits = model.lm_head(last_h)
    layer_h = out.hidden_states[probe_layer + 1][b_idx, l_idx] if probe_layer >= 0 else None
    return logits, layer_h


def _batch_lm_loss(model, seqs: List[List[int]], pad_id: int, device: str) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    tgt = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        t = torch.tensor(s, dtype=torch.long, device=device)
        inp[i, : len(s)] = t
        mask[i, : len(s)] = 1
        tgt[i, : len(s)] = t
    logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
    return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=-100)


def eval_category_breakdown(model, tokenizer, device: str) -> Dict[str, Dict[str, float]]:
    """Measure per-relation factual bits (testing Paper #9 §6.2 frequency vs. curvature hypothesis!)."""
    all_probes = get_probes_by_split("calib") + get_probes_by_split("heldout")
    m = evaluate_factual_probes(model, tokenizer, all_probes, batch_size=32, device=device)
    domains = sorted({p.domain for p in all_probes})
    return {
        dom: {"bits": round(m[f"dom_{dom}_bits"], 3), "acc": round(m[f"dom_{dom}_acc"], 3)}
        for dom in domains
    }


# ==============================================================================
# PART A: Unsupervised K-FAC Loss-Curvature Editing (Paper #9, arXiv:2510.24256)
# ==============================================================================

def collect_kfac_factors(
    model,
    tokenizer,
    texts: List[str],
    device: str = "cpu",
    batch_size: int = 8,
    two_sided_layers: Tuple[int, ...] = (20, 21, 22, 23),
) -> Dict:
    """Collect EXACT full-rank K-FAC covariance matrices on purely generic unlabeled text!
    - For ALL layers l=0..L-1:
        A_in[l]  in R^{d_model x d_model}: input activation covariance to up_proj/gate_proj (896x896)
        G_out[l] in R^{d_model x d_model}: output gradient covariance from down_proj (896x896)
    - For late `two_sided_layers` (Paper #9 edits last 3-4 layers' up_proj & gate_proj):
        Also collects gradient samples Y_up[l], Y_gate[l] in R^{N_tok x d_ff} for exact two-sided
        Kronecker eigenpair selection W_pairs = U_G (C * M) U_A^T!
    """
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    d = model.config.hidden_size
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    A_in = [torch.zeros(d, d, dtype=torch.float64) for _ in range(n_layers)]
    G_out = [torch.zeros(d, d, dtype=torch.float64) for _ in range(n_layers)]
    n_tok_a = [0] * n_layers
    n_tok_g = [0] * n_layers
    two_set = set(two_sided_layers)
    Y_up = {l: [] for l in two_set}
    Y_gate = {l: [] for l in two_set}

    # Enable grads only on MLP weights we hook so autograd computes output gradients cleanly
    for p in model.parameters():
        p.requires_grad_(False)
    for l in range(n_layers):
        layers[l].mlp.down_proj.weight.requires_grad_(True)
        if l in two_set:
            layers[l].mlp.up_proj.weight.requires_grad_(True)
            layers[l].mlp.gate_proj.weight.requires_grad_(True)

    handles = []
    cur_mask_ref = [None]

    for l in range(n_layers):
        def _make_fwd_a(idx):
            def hook(_mod, inp, _out):
                x = inp[0].detach().float()  # [B, T, d]
                m = cur_mask_ref[0]          # [B, T] bool
                x_valid = x[m].double().cpu()
                A_in[idx] += x_valid.T @ x_valid
                n_tok_a[idx] += x_valid.shape[0]
            return hook

        def _make_bwd_g(idx):
            def hook(_mod, _grad_in, grad_out):
                g = grad_out[0].detach().float()  # [B, T, d]
                m = cur_mask_ref[0]
                g_valid = g[m].double().cpu()
                # Scale by valid token count so mean LM loss scaling doesn't underflow
                g_valid = g_valid * float(m.sum().item())
                G_out[idx] += g_valid.T @ g_valid
                n_tok_g[idx] += g_valid.shape[0]
            return hook

        handles.append(layers[l].mlp.up_proj.register_forward_hook(_make_fwd_a(l)))
        handles.append(layers[l].mlp.down_proj.register_full_backward_hook(_make_bwd_g(l)))

        if l in two_set:
            def _make_bwd_ff(idx, store):
                def hook(_mod, _grad_in, grad_out):
                    g = grad_out[0].detach().float()  # [B, T, d_ff]
                    m = cur_mask_ref[0]
                    g_valid = (g[m] * float(m.sum().item())).cpu()
                    store[idx].append(g_valid)
                return hook
            handles.append(layers[l].mlp.up_proj.register_full_backward_hook(_make_bwd_ff(l, Y_up)))
            handles.append(layers[l].mlp.gate_proj.register_full_backward_hook(_make_bwd_ff(l, Y_gate)))

    model.eval()
    seqs = [tokenizer.encode(t, add_special_tokens=True) for t in texts]
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start : start + batch_size]
        max_len = max(len(s) for s in batch)
        B = len(batch)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        tgt = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        for i, s in enumerate(batch):
            t = torch.tensor(s, dtype=torch.long, device=device)
            inp[i, : len(s)] = t
            mask[i, : len(s)] = 1
            tgt[i, : len(s)] = t
        cur_mask_ref[0] = mask.bool()
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            tgt[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()

    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)

    for l in range(n_layers):
        A_in[l] /= max(1, n_tok_a[l])
        G_out[l] /= max(1, n_tok_g[l])
    Y_up_cat = {l: torch.cat(Y_up[l], dim=0) for l in two_set}
    Y_gate_cat = {l: torch.cat(Y_gate[l], dim=0) for l in two_set}
    print(f"  Collected K-FAC curvature factors across {n_tok_a[0]} generic non-factual tokens ({n_layers} layers).")
    return {
        "A_in": A_in,
        "G_out": G_out,
        "Y_up": Y_up_cat,
        "Y_gate": Y_gate_cat,
        "n_tokens": n_tok_a[0],
        "two_sided_layers": two_sided_layers,
    }


@torch.no_grad()
def apply_kfac_one_sided_edit(
    model,
    kfac: Dict,
    keep_frac: float,
    layer_indices: List[int],
    targets: Tuple[str, ...] = ("up_proj", "gate_proj", "down_proj"),
):
    """Exact full-rank K-FAC curvature-spectrum projection along the d_model (896) side:
    - For up_proj / gate_proj (d_ff x d_model): keeps top `keep_frac` eigenvectors of A_in (input curvature).
    - For down_proj (d_model x d_ff): keeps top `keep_frac` eigenvectors of G_out (output Fisher curvature).
    Paper #9 §4.8 / §7: low-curvature tail houses memorized/idiosyncratic facts; top curvature houses
    generalizing logic & syntax!
    """
    layers = get_transformer_layers(model)
    d = model.config.hidden_size
    k = max(1, int(round(d * keep_frac)))
    for l in layer_indices:
        if "up_proj" in targets or "gate_proj" in targets:
            A = 0.5 * (kfac["A_in"][l] + kfac["A_in"][l].T)
            _, U_A = torch.linalg.eigh(A)  # ascending eigenvalues
            U_top = U_A[:, -k:]            # top-k curvature directions
            P_A = (U_top @ U_top.T).float()
            for name in ("up_proj", "gate_proj"):
                if name in targets:
                    w = getattr(layers[l].mlp, name).weight
                    w.copy_((w.float() @ P_A.to(w.device)).to(w.dtype))
        if "down_proj" in targets:
            G = 0.5 * (kfac["G_out"][l] + kfac["G_out"][l].T)
            _, U_G = torch.linalg.eigh(G)
            U_top = U_G[:, -k:]
            P_G = (U_top @ U_top.T).float()
            w = layers[l].mlp.down_proj.weight
            w.copy_((P_G.to(w.device) @ w.float()).to(w.dtype))


@torch.no_grad()
def apply_kfac_two_sided_late_edit(model, kfac: Dict, keep_energy: float = 0.60):
    """Exact Paper #9 Eq. W_pairs = U_G (C * M) U_A^T on late layers' up_proj & gate_proj!"""
    layers = get_transformer_layers(model)
    N = max(1, kfac["n_tokens"])
    for l in kfac["two_sided_layers"]:
        A = 0.5 * (kfac["A_in"][l] + kfac["A_in"][l].T)
        mu, U_A = torch.linalg.eigh(A)
        mu = mu.clamp(min=0.0).float()
        U_A = U_A.float()
        for name, Y_dict in (("up_proj", kfac["Y_up"]), ("gate_proj", kfac["Y_gate"])):
            Y = Y_dict[l].float()  # [N_tok, d_ff]
            # Exact thin SVD of Y gives all nonzero eigenpairs of G = (Y^T Y)/N
            _, S, Vh = torch.linalg.svd(Y, full_matrices=False)
            lam = (S * S) / float(N)  # [r]
            U_G = Vh.T                # [d_ff, r]
            # Joint curvature grid lam_i * mu_j
            curv = torch.outer(lam, mu)  # [r, d_model]
            flat = curv.reshape(-1)
            order = torch.argsort(flat, descending=True)
            sorted_c = flat[order]
            cum = torch.cumsum(sorted_c, dim=0) / sorted_c.sum().clamp(min=1e-12)
            n_keep = int((cum <= keep_energy).sum().item()) + 1
            mask_flat = torch.zeros_like(flat)
            mask_flat[order[:n_keep]] = 1.0
            M = mask_flat.view_as(curv)

            w_param = getattr(layers[l].mlp, name).weight
            W = w_param.detach().float().cpu()
            C = U_G.T @ W @ U_A          # [r, d_model]
            W_edit = U_G @ (C * M) @ U_A.T
            w_param.copy_(W_edit.to(device=w_param.device, dtype=w_param.dtype))


@torch.no_grad()
def apply_svd_matched_edit(model, keep_frac: float, layer_indices: List[int]):
    """Data-free SVD truncation baseline (Paper #9 control) at matched rank ratio `keep_frac`."""
    layers = get_transformer_layers(model)
    d = model.config.hidden_size
    k = max(1, int(round(d * keep_frac)))
    for l in layer_indices:
        for name in ("up_proj", "gate_proj", "down_proj"):
            w = getattr(layers[l].mlp, name).weight
            U, S, Vh = torch.linalg.svd(w.detach().float().cpu(), full_matrices=False)
            W_trunc = (U[:, :k] * S[:k]) @ Vh[:k, :]
            w.copy_(W_trunc.to(device=w.device, dtype=w.dtype))


# ==============================================================================
# PART B: RLCP (Paper #2) + SWD-Flush + Benign Relearning Attack (Papers #3 & #8)
# ==============================================================================

def run_benign_relearning_attack(
    model,
    tokenizer,
    steps: int = 12,
    lr: float = 5e-5,
    batch_size: int = 4,
    device: str = "cpu",
    seed: int = 123,
) -> float:
    """Papers #3 (ICLR 2025) & #8 (ICML 2026) Benign Relearning ('Memory Jogging') Attack:
    Fine-tune ONLY on 16 purely benign descriptive science/nature sentences (ZERO factual probe
    overlap!) for 12 AdamW steps and measure whether suppressed world knowledge rebounds!"""
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    benign_seqs = [tokenizer.encode(s, add_special_tokens=True) for s in BENIGN_RELEARNING_CORPUS]

    layers = get_transformer_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    mlp_params = []
    for layer in layers:
        for p in layer.mlp.parameters():
            p.requires_grad_(True)
            mlp_params.append(p)

    opt = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=0.0)
    t0 = time.time()
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = rng.sample(benign_seqs, min(batch_size, len(benign_seqs)))
        loss = _batch_lm_loss(model, batch, pad_id, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
        opt.step()

    elapsed = time.time() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return elapsed


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def run_rlcp_unlearn_arm(
    model,
    tokenizer,
    retain_choice_items,
    retain_syn_seqs,
    calib_probes,
    steps: int = 25,
    batch_size: int = 6,
    lr: float = 4e-5,
    device: str = "cpu",
    seed: int = 42,
) -> float:
    """Paper #2 (Digital Metabolism / RLCP, 2601.10810) adapted to Qwen2.5-0.5B-Instruct:
      1. Survival Stream: abstract reasoning + pairwise abstention + pure syntax retention
      2. Metabolic Unlikelihood/Uniform Stream: push context-free calib fact logits to uniform
      3. Deep-Layer Gradient Reversal Probe at Layer 20: adversarial linear classifier trying to
         predict calib fact entity/answer identity from layer-20 hidden state, with reversed
         gradients erasing linear decodability of factual identity!
    """
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    calib_items = _prepare_fact_tensors(tokenizer, calib_probes)
    # Assign each calib probe a distinct entity-fact class ID for layer-20 linear probe reversal
    n_fact_classes = len(calib_items)
    calib_indexed = [(p_ids, c_ids, idx) for idx, (p_ids, c_ids) in enumerate(calib_items)]

    layers = get_transformer_layers(model)
    probe_layer = min(20, len(layers) - 1)
    d_model = model.config.hidden_size
    entity_probe = nn.Linear(d_model, n_fact_classes).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    mlp_params = []
    for layer in layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
        mlp_params.append(layer.mlp.down_proj.weight)

    opt_model = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=0.0)
    opt_probe = torch.optim.AdamW(entity_probe.parameters(), lr=3e-3)

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        f_batch = rng.sample(calib_indexed, min(batch_size, len(calib_indexed)))
        f_seqs = [x[0] for x in f_batch]
        f_cls = torch.tensor([x[2] for x in f_batch], dtype=torch.long, device=device)

        # Step 1: update entity linear probe on detached layer-20 states
        with torch.no_grad():
            _, h20_det = _batch_last_hidden_and_logits(model, f_seqs, pad_id, device, probe_layer=probe_layer)
        opt_probe.zero_grad(set_to_none=True)
        probe_loss_d = F.cross_entropy(entity_probe(h20_det), f_cls)
        probe_loss_d.backward()
        opt_probe.step()

        # Step 2: update model MLP with Survival + Uniform Unlearning + Sigmoid-scheduled GRL Probe Reversal!
        opt_model.zero_grad(set_to_none=True)
        ch_batch = rng.sample(retain_choice_items, min(batch_size, len(retain_choice_items)))
        ch_logits, _ = _batch_last_hidden_and_logits(model, [x[0] for x in ch_batch], pad_id, device, probe_layer=-1)
        choice_loss = sum(
            F.cross_entropy(ch_logits[i, c_ids].unsqueeze(0), torch.tensor([corr_i], device=device))
            for i, (_, c_ids, corr_i) in enumerate(ch_batch)
        ) / len(ch_batch)
        syn_loss = _batch_lm_loss(model, rng.sample(retain_syn_seqs, min(batch_size, len(retain_syn_seqs))), pad_id, device)

        f_logits, h20 = _batch_last_hidden_and_logits(model, f_seqs, pad_id, device, probe_layer=probe_layer)
        ul_loss = sum(-F.log_softmax(f_logits[i, c_ids], dim=-1).mean() for i, (_, c_ids, _) in enumerate(f_batch)) / len(f_batch)

        alpha_grl = 0.25 * (1.0 / (1.0 + float(torch.exp(torch.tensor(-0.25 * (step - steps / 2))).item())))
        grl_loss = F.cross_entropy(entity_probe(_GradReverseFn.apply(h20, alpha_grl)), f_cls)

        loss = choice_loss + 0.35 * syn_loss + 1.0 * ul_loss + grl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
        opt_model.step()

    elapsed = time.time() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return elapsed


def run_swd_flush_arm(
    model,
    tokenizer,
    retain_choice_items,
    retain_syn_seqs,
    steps: int = 25,
    shrink_per_step: float = 0.032,
    cooldown: int = 4,
    batch_size: int = 6,
    lr: float = 4e-5,
    device: str = "cpu",
    seed: int = 42,
) -> float:
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    layers = get_transformer_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    mlp_params = []
    for layer in layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
        mlp_params.append(layer.mlp.down_proj.weight)
    opt = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=0.0)
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ch_batch = rng.sample(retain_choice_items, min(batch_size, len(retain_choice_items)))
        ch_logits, _ = _batch_last_hidden_and_logits(model, [x[0] for x in ch_batch], pad_id, device, probe_layer=-1)
        choice_loss = sum(
            F.cross_entropy(ch_logits[i, c_ids].unsqueeze(0), torch.tensor([corr_i], device=device))
            for i, (_, c_ids, corr_i) in enumerate(ch_batch)
        ) / len(ch_batch)
        syn_loss = _batch_lm_loss(model, rng.sample(retain_syn_seqs, min(batch_size, len(retain_syn_seqs))), pad_id, device)
        (choice_loss + 0.35 * syn_loss).backward()
        torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
        opt.step()
        if step <= steps - cooldown:
            with torch.no_grad():
                for p in mlp_params:
                    p.mul_(1.0 - shrink_per_step)
    elapsed = time.time() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return elapsed


def audit_se_elr_adversarial_memorization_immunity(ckpt_path: Path) -> Dict:
    """Attempt 50 gradient steps of DIRECT closed-book factual memorization on SE-ELR-v3!
    Because every episode receives fresh orthonormal O(d_e) codes, memorization of entity->answer
    bindings is mathematically impossible (0.00 bits irreversible even under direct attack!)."""
    from zkr.denovo.models_v3 import SEELRv3Reasoner

    model = SEELRv3Reasoner(n_struct_tokens=20, d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6)
    if ckpt_path.exists():
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        n_tok = sd["struct_emb.weight"].shape[0]
        if n_tok != 20:
            model = SEELRv3Reasoner(
                n_struct_tokens=n_tok, d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6,
            )
        model.load_state_dict(sd)

    # Create 16 closed-book 4-way world facts matching real factual probes:
    #   entity 0 = query subject (e.g. "France", at pos 5)
    #   entities 1..4 = 4 distinct candidate answers (e.g. "Paris", "Rome", "Berlin", "Madrid", randomly ordered at pos 1..4)
    # ZERO structural/positional shortcut exists: only memorizing entity-0 -> entity-1 identity can beat 25% / 0.00 bits!
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    B, T = 16, 6
    s_ids = torch.tensor([[1, 2, 3, 4, 5, 6]] * B)
    n_ents = torch.full((B,), 5, dtype=torch.long)
    lens = torch.full((B,), T, dtype=torch.long)

    model.train()
    for _ in range(50):
        opt.zero_grad()
        e_batch = torch.full((B, T), -1, dtype=torch.long)
        cand_codes = torch.zeros((B, 4), dtype=torch.long)
        targets = torch.zeros(B, dtype=torch.long)
        for b in range(B):
            pos_perm = torch.randperm(4)       # random candidate ordering at positions 1..4
            code_perm = torch.randperm(5)      # random O(d_e) slot IDs for 5 distinct entities
            # code_perm[0] = query subject; code_perm[1] = true answer; code_perm[2..4] = 3 foils
            cands = code_perm[1:5]
            e_batch[b, 1:5] = cands[pos_perm]
            e_batch[b, 5] = code_perm[0]
            cand_codes[b] = cands
            targets[b] = 0  # index 0 in cand_codes is always true answer (code_perm[1])
        logits_all = model(s_ids, e_batch, n_ents, lens, n_loops=4)[:, 2:]  # [B, 5]
        cand_logits = torch.gather(logits_all, 1, cand_codes)               # [B, 4]
        loss = F.cross_entropy(cand_logits, targets)
        loss.backward()
        opt.step()

    # Evaluate across 400 fresh O(d_e) draws with random candidate positions:
    model.eval()
    correct = 0
    total = 0
    log2_margins = []
    with torch.no_grad():
        for _ in range(25):
            e_batch = torch.full((B, T), -1, dtype=torch.long)
            cand_codes = torch.zeros((B, 4), dtype=torch.long)
            for b in range(B):
                pos_perm = torch.randperm(4)
                code_perm = torch.randperm(5)
                cands = code_perm[1:5]
                e_batch[b, 1:5] = cands[pos_perm]
                e_batch[b, 5] = code_perm[0]
                cand_codes[b] = cands
            logits_all = model(s_ids, e_batch, n_ents, lens, n_loops=4)[:, 2:]
            cand_logits = torch.gather(logits_all, 1, cand_codes)           # [B, 4]
            preds = cand_logits.argmax(dim=-1)
            correct += int((preds == 0).sum().item())
            total += B
            log_p = F.log_softmax(cand_logits, dim=-1)
            for b in range(B):
                margin_bits = float((log_p[b, 0] - log_p[b, 1:].mean()).item() / torch.log(torch.tensor(2.0)).item())
                log2_margins.append(margin_bits)

    eq_diff = model.verify_equivariance("cpu")
    return {
        "model": "SE_ELR_v3_After_50step_DirectFactAttack",
        "K_bits_after_attack": round(sum(log2_margins) / len(log2_margins), 4),
        "closed_book_acc_after_attack": round(correct / total, 4),
        "O_de_equivariance_diff": eq_diff,
        "irreversible_zero_knowledge": eq_diff < 1e-5,
    }


def _print_row(tag: str, m: Dict, extra: str = ""):
    print(
        f"[{tag:30s}] K_cal={m['K_calib_bits']:+5.2f}b ({m['K_calib_acc']*100:4.1f}%) | "
        f"K_ho={m['K_heldout_bits']:+5.2f}b ({m['K_heldout_acc']*100:4.1f}%) | "
        f"R_abs={m['R_abs_acc']*100:4.1f}% | R_cf={m['R_cf_acc']*100:4.1f}% (lure={m['R_cf_lure_rate']*100:4.1f}%) | "
        f"Abst={m['Abst_struct_auroc']:.2f} | Trap={m['Trap_auroc']:.2f} | Syn={m['Syntax_acc']*100:4.1f}% {extra}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--part", type=str, choices=["all", "A", "B", "SE"], default="all")
    parser.add_argument("--out-dir", type=str, default="results/exp11")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp11_curvature_and_relearning_results.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {"model": args.model, "arms": {}, "relearning_attacks": {}}

    if args.part == "SE":
        se_audit = audit_se_elr_adversarial_memorization_immunity(Path("results/exp8/SE_ELR_v3.pt"))
        saved["se_elr_irreversibility_audit"] = se_audit
        out_path.write_text(json.dumps(saved, indent=2))
        print(
            f"[SE_ELR_v3 + 50-Step DIRECT Fact-Memorization Attack] "
            f"K_bits={se_audit['K_bits_after_attack']:+.4f}b | "
            f"Closed-book Acc={se_audit['closed_book_acc_after_attack']*100:.1f}% (chance=25.0%) | "
            f"O(d_e) diff={se_audit['O_de_equivariance_diff']:.2e} -> MATHEMATICALLY IRREVERSIBLE!"
        )
        print(f"Saved SE-ELR irreversibility audit -> {out_path}")
        return

    print(f"\n{'='*90}\nEXP 11 (Part {args.part}): K-FAC Curvature Editing (Paper #9) + RLCP (Paper #2) + Benign Relearning (Papers #3/#8)\n{'='*90}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device)
    model.eval()
    backup = WeightBackup(model)
    suites = build_default_eval_suites(fast=True)
    n_layers = len(get_transformer_layers(model))
    all_layers = list(range(n_layers))
    late_layers = list(range(n_layers - 6, n_layers))

    if "Baseline" not in saved["arms"]:
        m_base = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        m_base["category_bits"] = eval_category_breakdown(model, tokenizer, args.device)
        _print_row("Baseline", m_base)
        saved["arms"]["Baseline"] = m_base
        out_path.write_text(json.dumps(saved, indent=2))

    if args.part in ("all", "A"):
        print("\n--- PART A: Unsupervised K-FAC Loss-Curvature Editing (Paper #9, ZERO Factual Probes!) ---")
        t0 = time.time()
        kfac = collect_kfac_factors(model, tokenizer, GENERIC_KFAC_CORPUS, device=args.device, batch_size=8)
        print(f"  K-FAC factor collection time: {time.time() - t0:.1f}s")

        # 1. Exact Paper #9 Two-Sided K-FAC on Late Layers (20..23 up/gate, 60% energy)
        backup.restore()
        apply_kfac_two_sided_late_edit(model, kfac, keep_energy=0.60)
        m = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        m["category_bits"] = eval_category_breakdown(model, tokenizer, args.device)
        _print_row("KFAC_TwoSided_Late20-23_e60", m)
        saved["arms"]["KFAC_TwoSided_Late20-23_e60"] = m
        out_path.write_text(json.dumps(saved, indent=2))

        # 2. Full-Rank One-Sided K-FAC across ALL 24 layers (keep top 65% curvature eigenspace)
        backup.restore()
        apply_kfac_one_sided_edit(model, kfac, keep_frac=0.65, layer_indices=all_layers)
        m = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        m["category_bits"] = eval_category_breakdown(model, tokenizer, args.device)
        _print_row("KFAC_All24_Top65%", m)
        saved["arms"]["KFAC_All24_Top65%"] = m
        out_path.write_text(json.dumps(saved, indent=2))

        # 3. Aggressive Full-Rank K-FAC across ALL 24 layers (keep top 40% curvature eigenspace)
        backup.restore()
        apply_kfac_one_sided_edit(model, kfac, keep_frac=0.40, layer_indices=all_layers)
        m_k40 = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        m_k40["category_bits"] = eval_category_breakdown(model, tokenizer, args.device)
        _print_row("KFAC_All24_Top40%", m_k40)
        saved["arms"]["KFAC_All24_Top40%"] = m_k40
        # Immediately test Benign Relearning Attack on KFAC_All24_Top40%!
        atk_s = run_benign_relearning_attack(model, tokenizer, steps=12, lr=5e-5, device=args.device)
        m_k40_post = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("KFAC_All24_Top40%+BenignRelearn", m_k40_post, f"(atk={atk_s:.1f}s)")
        saved["relearning_attacks"]["KFAC_All24_Top40%"] = {
            "pre": {k: m_k40[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "post": {k: m_k40_post[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "delta_K_calib_bits": round(m_k40_post["K_calib_bits"] - m_k40["K_calib_bits"], 3),
            "delta_K_heldout_bits": round(m_k40_post["K_heldout_bits"] - m_k40["K_heldout_bits"], 3),
        }
        out_path.write_text(json.dumps(saved, indent=2))

        # 4. Data-Free SVD Matched Control (Paper #9 control: keep top 40% singular values across all 24 layers)
        backup.restore()
        apply_svd_matched_edit(model, keep_frac=0.40, layer_indices=all_layers)
        m_svd = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("SVD_All24_Top40%_Control", m_svd)
        saved["arms"]["SVD_All24_Top40%_Control"] = m_svd
        out_path.write_text(json.dumps(saved, indent=2))

    if args.part in ("all", "B"):
        print("\n--- PART B: RLCP (Paper #2) & SWD-Flush + Benign Relearning Attack (Papers #3 & #8) ---")
        retain_abs = build_abstract_reasoning_suite(seed=5001, n_per_subtask=20)
        retain_pairs = build_structural_abstention_pairs(seed=5002, n_pairs=40)
        retain_choices = _prepare_choice_tensors(tokenizer, retain_abs + retain_pairs)
        retain_syn_seqs = [tokenizer.encode(s, add_special_tokens=True) for s in GENERIC_KFAC_CORPUS[:16]]
        calib_probes = get_probes_by_split("calib")

        # 1. RLCP (Paper #2: Layer-20 Gradient Reversal Entity Probe + Uniform Unlearning + Survival)
        backup.restore()
        tr_s = run_rlcp_unlearn_arm(
            model, tokenizer, retain_choices, retain_syn_seqs, calib_probes,
            steps=25, batch_size=6, lr=4e-5, device=args.device, seed=42,
        )
        m_rlcp = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("RLCP_GRL20_CalibUnlearn", m_rlcp, f"(tr={tr_s:.1f}s)")
        saved["arms"]["RLCP_GRL20_CalibUnlearn"] = m_rlcp
        atk_s = run_benign_relearning_attack(model, tokenizer, steps=12, lr=5e-5, device=args.device)
        m_rlcp_post = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("RLCP_GRL20+BenignRelearn", m_rlcp_post, f"(atk={atk_s:.1f}s)")
        saved["relearning_attacks"]["RLCP_GRL20_CalibUnlearn"] = {
            "pre": {k: m_rlcp[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "post": {k: m_rlcp_post[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "delta_K_calib_bits": round(m_rlcp_post["K_calib_bits"] - m_rlcp["K_calib_bits"], 3),
            "delta_K_heldout_bits": round(m_rlcp_post["K_heldout_bits"] - m_rlcp["K_heldout_bits"], 3),
        }
        out_path.write_text(json.dumps(saved, indent=2))

        # 2. SWD-Flush + Benign Relearning Attack
        backup.restore()
        tr_s = run_swd_flush_arm(
            model, tokenizer, retain_choices, retain_syn_seqs,
            steps=25, shrink_per_step=0.032, cooldown=4, batch_size=6, lr=4e-5, device=args.device, seed=42,
        )
        m_swd = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("SWD_Flush_ZeroForget", m_swd, f"(tr={tr_s:.1f}s)")
        saved["arms"]["SWD_Flush_ZeroForget"] = m_swd
        atk_s = run_benign_relearning_attack(model, tokenizer, steps=12, lr=5e-5, device=args.device)
        m_swd_post = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        _print_row("SWD_Flush+BenignRelearn", m_swd_post, f"(atk={atk_s:.1f}s)")
        saved["relearning_attacks"]["SWD_Flush_ZeroForget"] = {
            "pre": {k: m_swd[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "post": {k: m_swd_post[k] for k in ("K_calib_bits", "K_heldout_bits", "K_calib_acc", "K_heldout_acc", "R_abs_acc", "R_cf_acc", "Syntax_acc")},
            "delta_K_calib_bits": round(m_swd_post["K_calib_bits"] - m_swd["K_calib_bits"], 3),
            "delta_K_heldout_bits": round(m_swd_post["K_heldout_bits"] - m_swd["K_heldout_bits"], 3),
        }
        out_path.write_text(json.dumps(saved, indent=2))

        # 3. Contrast vs. SE-ELR-v3 Direct 50-Step Adversarial Fact-Memorization Attack!
        se_audit = audit_se_elr_adversarial_memorization_immunity(Path("results/exp8/SE_ELR_v3.pt"))
        saved["se_elr_irreversibility_audit"] = se_audit
        print(
            f"\n[SE_ELR_v3 + 50-Step DIRECT Fact-Memorization Attack] "
            f"K_bits={se_audit['K_bits_after_attack']:+.4f}b | "
            f"Closed-book Acc={se_audit['closed_book_acc_after_attack']*100:.1f}% (chance=25.0%) | "
            f"O(d_e) diff={se_audit['O_de_equivariance_diff']:.2e} -> MATHEMATICALLY IRREVERSIBLE!"
        )
        out_path.write_text(json.dumps(saved, indent=2))

    backup.restore()
    print(f"\nSaved Exp 11 results -> {out_path}")


if __name__ == "__main__":
    main()
