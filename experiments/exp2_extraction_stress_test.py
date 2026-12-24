#!/usr/bin/env python3
"""Experiment 2 (Track 1 Deep Dive): Twin-Worlds Equivariance, Ephemeral Entity Canonicalization,
and Commit-Abstain Circuit (CAC) Linear Probing — BEFORE and AFTER Weight-Level Surgery!"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.reasoning_suite import (
    build_abstract_reasoning_suite,
    build_counterfactual_suite,
    build_realworld_trap_pairs,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)
from zkr.extraction.epistemic_head import (
    evaluate_commit_abstain_probe,
    evaluate_twin_worlds_and_canonicalization,
)
from zkr.extraction.surgery import (
    WeightBackup,
    apply_contrastive_neuron_pruning,
    apply_knp_projection,
    collect_contrastive_mlp_stats,
    get_transformer_layers,
    layer_band_indices,
)


def run_for_model(model_name: str, out_dir: Path, batch_size: int = 16, device: str = "cpu", dtype: torch.dtype = torch.bfloat16):
    print(f"\n{'='*80}\nEXP 2 (Twin-Worlds + Canonicalization + CAC Probe): {model_name} (dtype={dtype})\n{'='*80}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    num_layers = len(get_transformer_layers(model))
    backup = WeightBackup(model)

    is_cpu = not device.startswith("cuda")
    cf_suite = build_counterfactual_suite(seed=101, n_examples=20 if is_cpu else 36)
    trap_all = build_realworld_trap_pairs(seed=303)
    trap_suite = trap_all[:24] if is_cpu else trap_all
    struct_test = build_structural_abstention_pairs(seed=202, n_pairs=12 if is_cpu else 24)
    struct_probe_train = build_structural_abstention_pairs(seed=777, n_pairs=20 if is_cpu else 30)

    def _run_suite(label: str) -> dict:
        t0 = time.time()
        tw_cf = evaluate_twin_worlds_and_canonicalization(model, tokenizer, cf_suite, n_twins=2, batch_size=batch_size, device=device)
        tw_trap = evaluate_twin_worlds_and_canonicalization(model, tokenizer, trap_suite, n_twins=2, batch_size=batch_size, device=device)
        tw_struct = evaluate_twin_worlds_and_canonicalization(model, tokenizer, struct_test, n_twins=2, batch_size=batch_size, device=device)
        cac = evaluate_commit_abstain_probe(model, tokenizer, struct_probe_train, struct_test, trap_suite, batch_size=batch_size, device=device)
        dt = time.time() - t0
        print(
            f"[{label:24s}] CF: orig={tw_cf['orig_acc']*100:4.1f}%(lure={tw_cf['orig_lure_rate']*100:4.1f}%) -> "
            f"canon={tw_cf['canon_acc']*100:4.1f}%(lure={tw_cf['canon_lure_rate']*100:4.1f}%) | "
            f"Trap: orig={tw_trap['orig_acc']*100:4.1f}%(lure={tw_trap['orig_lure_rate']*100:4.1f}%) -> "
            f"canon={tw_trap['canon_acc']*100:4.1f}%(lure={tw_trap['canon_lure_rate']*100:4.1f}%), "
            f"AUROC(raw={tw_trap['raw_abst_auroc']:.2f}, canon={tw_trap['canon_abst_auroc']:.2f}, jsd={tw_trap['equiv_jsd_auroc']:.2f}, tw={tw_trap['tw_combined_auroc']:.2f}) | "
            f"CAC Probe: struct={cac['best_struct_auroc']:.2f}@L{cac['best_layer']}, trap_xfer={cac['transfer_trap_auroc_at_best_layer']:.2f} (max={cac['max_trap_auroc']:.2f}) ({dt:.1f}s)"
        )
        return {
            "model": model_name,
            "label": label,
            "cf": tw_cf,
            "trap": tw_trap,
            "struct": tw_struct,
            "cac": cac,
        }

    out = []
    out.append(_run_suite("baseline"))

    calib_facts = [p.prompt for p in get_probes_by_split("calib")]
    calib_reason = [e.prompt for e in build_abstract_reasoning_suite(seed=999, n_per_subtask=10)] + [
        s.good for s in build_syntax_control_suite()[:15]
    ]
    stats = collect_contrastive_mlp_stats(model, tokenizer, calib_facts, calib_reason, batch_size=batch_size, device=device)

    backup.restore()
    apply_knp_projection(model, stats, layer_band_indices(num_layers, "all"), erase_fraction=0.05, mode="whitened_knp", reg=1e-2)
    out.append(_run_suite("after_whitened_knp_0.05"))

    backup.restore()
    apply_contrastive_neuron_pruning(model, stats, layer_band_indices(num_layers, "all"), prune_fraction=0.15, mode="contrastive")
    out.append(_run_suite("after_cnp_0.15"))

    backup.restore()
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "__")
    p = out_dir / f"exp2_{slug}.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Exp 2 -> {p}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct"])
    parser.add_argument("--out-dir", type=str, default="results/exp2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dtype == "auto":
        dt = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    else:
        dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    for m in args.models:
        run_for_model(m, Path(args.out_dir), batch_size=args.batch_size, device=args.device, dtype=dt)


if __name__ == "__main__":
    main()
