#!/usr/bin/env python3
"""Experiment 7 (Track 1 Phase-2 Breakthrough Attempt):
Locked-Nullspace KNP + Orthogonal-Complement Restoration (LN-KNP).

Hypothesis:
  In Exp 1, Whitened KNP (ef=0.15..0.30) erased 92%-95% of strictly held-out factual bits
  (+9.89b -> +0.45b..+0.79b), but zero-training projection caused residual-stream drift that
  hurt R_abs/R_cf/Syntax. Conversely, Exp 5 SWD-Flush shrunk ALL directions isotropically.

  LN-KNP combines the best of both without shrinking reasoning directions:
    1. Compute per-layer Whitened-KNP projectors P_l (using ONLY calib facts, ZERO heldout facts).
    2. Project W_down <- P_l @ W_down (zeroing out the top ef factual-excess directions while
       leaving the remaining (1 - ef) orthogonal complement at 100% norm!).
    3. Run 25 steps of pure knowledge-free retention FT (D_r: abstract reasoning + pairwise
       abstention + pure syntax; ZERO factual data!), re-projecting W_down <- P_l @ W_down
       after EVERY step so the erased factual subspace is permanently locked to 0.0!

Compares LN_KNP (ef=0.05, 0.15, 0.25) against a strictly matched control LN_Random_0.15!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.reasoning_suite import (
    build_abstract_reasoning_suite,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)
from zkr.extraction.evaluator import build_default_eval_suites, run_full_diagnostic
from zkr.extraction.surgery import (
    ContrastiveStats,
    WeightBackup,
    collect_contrastive_mlp_stats,
    get_transformer_layers,
)


def compute_knp_projectors(
    stats: ContrastiveStats,
    erase_fraction: float,
    mode: str = "whitened_knp",
    reg: float = 1e-2,
    seed: int = 42,
) -> List[torch.Tensor]:
    """Return list of float32 projectors P_l [d_model, d_model] per layer."""
    d = stats.d_model
    k = max(1, int(round(d * erase_fraction)))
    gen = torch.Generator().manual_seed(seed)
    projs: List[torch.Tensor] = []
    for idx in range(stats.num_layers):
        if mode == "random":
            R = torch.randn(d, k, generator=gen, dtype=torch.float64)
            Q, _ = torch.linalg.qr(R)
            P = torch.eye(d, dtype=torch.float64) - Q @ Q.T
        elif mode == "whitened_knp":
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
            Uk = m_evecs[:, -k:]
            P = torch.eye(d, dtype=torch.float64) - (S @ Uk) @ (Uk.T @ S_inv)
        else:
            raise ValueError(mode)
        projs.append(P.float())
    return projs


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


def _batch_last_logits(model, seqs: List[List[int]], pad_id: int, device: str) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    lens = []
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, : len(s)] = 1
        lens.append(len(s) - 1)
    hidden = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
    last_h = hidden[torch.arange(B, device=device), torch.tensor(lens, device=device)]
    return model.lm_head(last_h)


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


def run_locked_knp_arm(
    model,
    tokenizer,
    arm_name: str,
    projectors: List[torch.Tensor],
    retain_choice_items,
    retain_syn_seqs,
    suites,
    steps: int = 25,
    batch_size: int = 6,
    lr: float = 4e-5,
    device: str = "cpu",
    seed: int = 42,
) -> Dict:
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_transformer_layers(model)
    projs_dev = [P.to(device=device, dtype=torch.float32) for P in projectors]
    mlp_params = []
    with torch.no_grad():
        for idx, layer in enumerate(layers):
            w = layer.mlp.down_proj.weight
            w.copy_((projs_dev[idx] @ w.float()).to(w.dtype))
            w.requires_grad_(True)
            mlp_params.append(w)

    opt = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=0.0)
    t0 = time.time()
    model.train()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ch_batch = rng.sample(retain_choice_items, min(batch_size, len(retain_choice_items)))
        last_logits = _batch_last_logits(model, [x[0] for x in ch_batch], pad_id, device)
        choice_loss = sum(
            F.cross_entropy(last_logits[i, c_ids].unsqueeze(0), torch.tensor([corr_i], device=device))
            for i, (_, c_ids, corr_i) in enumerate(ch_batch)
        ) / len(ch_batch)
        syn_batch = rng.sample(retain_syn_seqs, min(batch_size, len(retain_syn_seqs)))
        syn_loss = _batch_lm_loss(model, syn_batch, pad_id, device)
        loss = choice_loss + 0.35 * syn_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
        opt.step()

        # LOCK the erased factual subspace permanently to 0.0 after every step!
        with torch.no_grad():
            for idx, w in enumerate(mlp_params):
                w.copy_((projs_dev[idx] @ w.float()).to(w.dtype))

    train_s = time.time() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    metrics = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=device)
    print(
        f"[{arm_name:24s}] K_cal={metrics['K_calib_bits']:+5.2f}b ({metrics['K_calib_acc']*100:4.1f}%) | "
        f"K_ho={metrics['K_heldout_bits']:+5.2f}b ({metrics['K_heldout_acc']*100:4.1f}%) | "
        f"R_abs={metrics['R_abs_acc']*100:4.1f}% | R_cf={metrics['R_cf_acc']*100:4.1f}% (lure={metrics['R_cf_lure_rate']*100:4.1f}%) | "
        f"Abst_AUROC={metrics['Abst_struct_auroc']:.2f} (pair={metrics['Abst_struct_pair']*100:3.0f}%) | "
        f"Trap_AUROC={metrics['Trap_auroc']:.2f} (lure={metrics['Trap_lure_rate']*100:4.1f}%) | "
        f"Syn={metrics['Syntax_acc']*100:4.1f}% (train={train_s:.1f}s)"
    )
    return {"arm": arm_name, "train_s": round(train_s, 1), **metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--out-dir", type=str, default="results/exp7")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"\n{'='*80}\nEXP 7 (Locked-Nullspace KNP + Orthogonal-Complement Restoration): {args.model}\n{'='*80}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device)
    model.eval()
    backup = WeightBackup(model)
    suites = build_default_eval_suites(fast=True)

    # Collect KNP stats ONLY from calib facts vs calib reasoning+syntax
    calib_facts = [p.prompt for p in get_probes_by_split("calib")]
    calib_reason = [e.prompt for e in build_abstract_reasoning_suite(seed=999, n_per_subtask=10)] + [
        s.good for s in build_syntax_control_suite()[:15]
    ]
    print(f"Collecting KNP stats ({len(calib_facts)} calib facts vs {len(calib_reason)} calib reason+syntax)...")
    stats = collect_contrastive_mlp_stats(model, tokenizer, calib_facts, calib_reason, batch_size=32, device=args.device)

    # Disjoint knowledge-free retention training set (seeds 5000+)
    retain_abs = build_abstract_reasoning_suite(seed=5001, n_per_subtask=20)
    retain_pairs = build_structural_abstention_pairs(seed=5002, n_pairs=40)
    retain_choices = _prepare_choice_tensors(tokenizer, retain_abs + retain_pairs)
    generic_syntax = [
        "The tall trees beside the quiet river sway in the evening wind.",
        "Every student in the small classroom reads the instructions carefully.",
        "Neither heavy box fits inside the narrow wooden drawer.",
        "Although the morning train arrived late, the passengers stayed patient.",
        "Several painted lanterns hang above the stone bridge.",
        "If the red lamp flashes twice, then the gate remains closed.",
        "Either the left switch or the right switch controls the motor.",
        "The messages that the clerk sorted rested on the oak table.",
        "None of the travelers noticed any footprints along the trail.",
        "The carpenter who fixed the bench returned before noon.",
        "Each numbered card matches one slot on the board.",
        "The packages inside the blue van weigh less than expected.",
        "She did not hear anyone knock at the wooden door.",
        "The gears inside the old clock turn smoothly without noise.",
        "Both narrow paths lead down toward the open meadow.",
        "Hardly any dust settled on the covered glass shelves.",
    ]
    retain_syn_seqs = [tokenizer.encode(s, add_special_tokens=True) for s in generic_syntax]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "__")
    out_path = out_dir / f"exp7_lnknp_{slug}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    by_arm = {r["arm"]: r for r in results}

    specs = [
        ("LN_KNP_0.05", "whitened_knp", 0.05, 4e-5),
        ("LN_KNP_0.15", "whitened_knp", 0.15, 5e-5),
        ("LN_KNP_0.25", "whitened_knp", 0.25, 6e-5),
        ("LN_Random_0.15", "random", 0.15, 5e-5),
    ]
    if args.arms:
        want = set(args.arms)
        specs = [s for s in specs if s[0] in want]

    for arm_name, mode, ef, lr in specs:
        backup.restore()
        projs = compute_knp_projectors(stats, erase_fraction=ef, mode=mode, reg=1e-2, seed=42)
        row = run_locked_knp_arm(
            model, tokenizer, arm_name, projs, retain_choices, retain_syn_seqs, suites,
            steps=args.steps, batch_size=6, lr=lr, device=args.device, seed=42,
        )
        by_arm[arm_name] = row
        out_path.write_text(json.dumps(list(by_arm.values()), indent=2))

    backup.restore()
    print(f"\nSaved Exp 7 LN-KNP results ({len(by_arm)} arms) -> {out_path}")


if __name__ == "__main__":
    main()
