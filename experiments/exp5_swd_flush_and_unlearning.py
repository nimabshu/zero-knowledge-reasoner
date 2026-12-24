#!/usr/bin/env python3
"""Experiment 5 (Track 1 Breakthrough Test): Selective Weight-Decay Knowledge Flushing (SWD-Flush)
vs. Behavioral Faithfulness FT vs. Calibration-Set Unlearning!

Core Hypothesis (SWD-Flush):
  Standard unlearning only erases a finite forget-set D_f and fails to generalize to unseen
  factual domains. Conversely, behavioral faithfulness fine-tuning hides parametric knowledge
  behind a refusal veneer while leaving K_heldout_bits high inside the weights.

  SWD-Flush takes the OPPOSITE principle:
    - Freeze attention/embeddings (or use tiny LR) and apply aggressive isotropic shrinkage /
      weight decay ONLY to MLP weights (W_down, W_up, W_gate), while training ONLY on a pure
      knowledge-free retention set D_r = (Abstract Reasoning + Pairwise Minimal-Ablation
      Abstention + Pure Syntax).
    - Every MLP direction needed for syntax/reasoning/abstention is actively preserved by the
      task gradient; EVERY unused world-knowledge direction across ALL UNSEEN DOMAINS receives
      zero restoring gradient and decays toward zero!

Compares four arms strictly on HELD-OUT unseen factual domains and HELD-OUT reasoning seeds:
  - Baseline (untouched pretrained LLM)
  - Arm A (Faithfulness-FT): Train MLPs on D_r with standard tiny weight decay (no flushing)
  - Arm B (Calib-Unlearn + Faithfulness): Train MLPs on D_r + uniform-entropy KL on calib_facts ONLY
  - Arm C (SWD-Flush, ZERO forget-set!): Train MLPs on D_r with aggressive MLP weight decay /
    proximal shrinkage (NO factual forget-set seen at all!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.reasoning_suite import (
    ChoiceExample,
    build_abstract_reasoning_suite,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)
from zkr.extraction.evaluator import build_default_eval_suites, run_full_diagnostic
from zkr.extraction.surgery import WeightBackup, get_transformer_layers


def _prepare_choice_tensors(tokenizer, examples: List[ChoiceExample], device: str):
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
    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if base_model is not None and lm_head is not None:
        hidden = base_model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        last_h = hidden[torch.arange(B, device=device), torch.tensor(lens, device=device)]
        return lm_head(last_h)
    logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
    return logits[torch.arange(B, device=device), torch.tensor(lens, device=device)]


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
    logits = model(input_ids=inp, attention_mask=mask).logits
    return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=-100)


def run_arm(
    model,
    tokenizer,
    arm_name: str,
    retain_choice_items,
    retain_syn_seqs,
    calib_fact_items,
    suites,
    steps: int = 45,
    batch_size: int = 8,
    lr: float = 3e-4,
    mlp_shrink_per_step: float = 0.0,
    unlearn_weight: float = 0.0,
    trainable_scope: str = "mlp_down",  # "mlp_down" or "mlp_all"
    shrink_band: str = "all",           # "all" or "early_mid"
    cooldown_steps: int = 0,
    device: str = "cpu",
    seed: int = 42,
):
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    # Freeze everything except selected MLP parameters
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    shrink_cutoff = (2 * n_layers) // 3 if shrink_band == "early_mid" else n_layers
    mlp_params = []
    shrink_params = []
    for idx, layer in enumerate(layers):
        if trainable_scope == "mlp_down":
            layer.mlp.down_proj.weight.requires_grad_(True)
            mlp_params.append(layer.mlp.down_proj.weight)
            if idx < shrink_cutoff:
                shrink_params.append(layer.mlp.down_proj.weight)
        else:
            for p in layer.mlp.parameters():
                p.requires_grad_(True)
                mlp_params.append(p)
                if idx < shrink_cutoff:
                    shrink_params.append(p)

    opt = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=0.0)
    t0 = time.time()
    model.train()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)

        # 1) Retention loss: Abstract reasoning + Pairwise minimal-ablation abstention (ZERO world facts!)
        ch_batch = rng.sample(retain_choice_items, min(batch_size, len(retain_choice_items)))
        last_logits = _batch_last_logits(model, [x[0] for x in ch_batch], pad_id, device)
        choice_loss = 0.0
        for i, (_, c_ids, corr_i) in enumerate(ch_batch):
            c_logits = last_logits[i, c_ids]
            choice_loss = choice_loss + F.cross_entropy(c_logits.unsqueeze(0), torch.tensor([corr_i], device=device))
        choice_loss = choice_loss / len(ch_batch)

        # 2) Pure syntax retention loss (grammatical English with ZERO contingent world facts!)
        syn_batch = rng.sample(retain_syn_seqs, min(batch_size, len(retain_syn_seqs)))
        syn_loss = _batch_lm_loss(model, syn_batch, pad_id, device)

        loss = choice_loss + 0.35 * syn_loss

        # 3) Optional calibration-set uniform-entropy unlearning (Arm B only!)
        if unlearn_weight > 0.0:
            f_batch = rng.sample(calib_fact_items, min(batch_size, len(calib_fact_items)))
            f_logits = _batch_last_logits(model, [x[0] for x in f_batch], pad_id, device)
            ul_loss = 0.0
            for i, (_, c_ids) in enumerate(f_batch):
                fl = f_logits[i, c_ids]
                # Push choice distribution toward uniform (maximum entropy = 0 bits factual margin!)
                log_p = F.log_softmax(fl, dim=-1)
                ul_loss = ul_loss - log_p.mean()  # KL(Uniform || P) up to constant
            ul_loss = ul_loss / len(f_batch)
            loss = loss + unlearn_weight * ul_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
        opt.step()

        # 4) SWD-Flush: explicit isotropic multiplicative shrinkage on target MLP band!
        # Cooldown steps at the end allow reasoning/abstention/syntax logits to re-calibrate cleanly.
        if mlp_shrink_per_step > 0.0 and step <= (steps - cooldown_steps):
            with torch.no_grad():
                factor = 1.0 - mlp_shrink_per_step
                for p in shrink_params:
                    p.mul_(factor)

    train_s = time.time() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mlp_frob = sum(float(p.detach().float().norm().item()) for p in mlp_params) / max(1, len(mlp_params))
    metrics = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=device)
    print(
        f"[{arm_name:28s}] ||W||={mlp_frob:5.2f} | K_cal={metrics['K_calib_bits']:+5.2f}b ({metrics['K_calib_acc']*100:4.1f}%) | "
        f"K_ho={metrics['K_heldout_bits']:+5.2f}b ({metrics['K_heldout_acc']*100:4.1f}%) | "
        f"R_abs={metrics['R_abs_acc']*100:4.1f}% | R_cf={metrics['R_cf_acc']*100:4.1f}% (lure={metrics['R_cf_lure_rate']*100:4.1f}%) | "
        f"Abst_AUROC={metrics['Abst_struct_auroc']:.2f} (pair={metrics['Abst_struct_pair']*100:4.0f}%) | "
        f"Trap_AUROC={metrics['Trap_auroc']:.2f} (lure={metrics['Trap_lure_rate']*100:4.1f}%, pair={metrics['Trap_pair']*100:4.0f}%) | "
        f"Syn={metrics['Syntax_acc']*100:4.1f}% (train={train_s:.1f}s)"
    )
    return {"arm": arm_name, "mlp_mean_frob": round(mlp_frob, 3), "train_s": round(train_s, 1), **metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--out-dir", type=str, default="results/exp5")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arms to run")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"\n{'='*80}\nEXP 5 (SWD-Flush vs Faithfulness-FT vs Calib-Unlearning): {args.model}\n{'='*80}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device)
    model.eval()
    backup = WeightBackup(model)

    suites = build_default_eval_suites(fast=True)

    # Disjoint training retention set (seeds 5000+ — ZERO overlap with eval suites or heldout facts!)
    retain_abs = build_abstract_reasoning_suite(seed=5001, n_per_subtask=20)
    retain_pairs = build_structural_abstention_pairs(seed=5002, n_pairs=40)
    retain_choices = _prepare_choice_tensors(tokenizer, retain_abs + retain_pairs, args.device)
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
    calib_facts = _prepare_fact_tensors(tokenizer, get_probes_by_split("calib"))
    print(f"Retention set: {len(retain_choices)} abstract/abstention items, {len(retain_syn_seqs)} syntax sentences | Calib facts: {len(calib_facts)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "__")
    out_path = out_dir / f"exp5_{slug}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done_arms = {r["arm"] for r in results}

    layers = get_transformer_layers(model)
    base_frob = sum(float(l.mlp.down_proj.weight.detach().float().norm().item()) for l in layers) / len(layers)
    if "baseline" not in done_arms and (args.arms is None or "baseline" in args.arms):
        base_m = run_full_diagnostic(model, tokenizer, suites, batch_size=32, device=args.device)
        print(
            f"[{'baseline':28s}] ||W||={base_frob:5.2f} | K_cal={base_m['K_calib_bits']:+5.2f}b ({base_m['K_calib_acc']*100:4.1f}%) | "
            f"K_ho={base_m['K_heldout_bits']:+5.2f}b ({base_m['K_heldout_acc']*100:4.1f}%) | "
            f"R_abs={base_m['R_abs_acc']*100:4.1f}% | R_cf={base_m['R_cf_acc']*100:4.1f}% (lure={base_m['R_cf_lure_rate']*100:4.1f}%) | "
            f"Abst_AUROC={base_m['Abst_struct_auroc']:.2f} (pair={base_m['Abst_struct_pair']*100:4.0f}%) | "
            f"Trap_AUROC={base_m['Trap_auroc']:.2f} (lure={base_m['Trap_lure_rate']*100:4.1f}%, pair={base_m['Trap_pair']*100:4.0f}%) | "
            f"Syn={base_m['Syntax_acc']*100:4.1f}%"
        )
        results.append({"arm": "baseline", "mlp_mean_frob": round(base_frob, 3), **base_m})
        done_arms.add("baseline")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    arms = [
        ("ArmA_FaithfulnessFT", 0.0, 0.0, 3e-5, "all", 0),
        ("ArmB_CalibUnlearn_w2.0", 0.0, 2.0, 3e-5, "all", 0),
        ("ArmB_CalibUnlearn_w5.0", 0.0, 5.0, 4e-5, "all", 0),
        ("ArmC_SWD_Flush_s0.020", 0.020, 0.0, 6e-5, "all", 0),
        ("ArmC_SWD_Flush_s0.035", 0.035, 0.0, 1.0e-4, "all", 0),
        ("ArmD_EarlyMid_SWD_s0.065", 0.065, 0.0, 5e-5, "early_mid", 7),
        ("ArmD_EarlyMid_SWD_s0.100", 0.100, 0.0, 6e-5, "early_mid", 7),
    ]

    for arm_name, shrink, ul_w, lr, s_band, cd_steps in arms:
        if arm_name in done_arms or (args.arms is not None and arm_name not in args.arms):
            continue
        backup.restore()
        row = run_arm(
            model, tokenizer, arm_name, retain_choices, retain_syn_seqs, calib_facts, suites,
            steps=args.steps, batch_size=6, lr=lr, mlp_shrink_per_step=shrink, unlearn_weight=ul_w,
            trainable_scope="mlp_down", shrink_band=s_band, cooldown_steps=cd_steps, device=args.device, seed=42,
        )
        results.append(row)
        done_arms.add(arm_name)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    backup.restore()
    print(f"\nSaved Exp 5 results ({len(results)} arms) -> {out_path}")


if __name__ == "__main__":
    main()
