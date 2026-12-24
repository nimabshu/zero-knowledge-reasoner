#!/usr/bin/env python3
"""Experiment 1 (Track 1): Pretrained LLM Baselines & Weight-Level Knowledge-Stripping Surgeries.

Tests four hypotheses on real pretrained models (Qwen2.5-0.5B-Instruct & SmolLM2-135M-Instruct):
  - H1.1: Layer-band MLP attenuation (early / mid / late / early_mid / all) vs Attention control
  - H1.2: LASER / SVD rank truncation (keep top-k) vs Anti-SVD (drop top-k)
  - H1.3: Contrastive Knowledge-Nullspace Projection (whitened KNP, orth KNP, Fact-PCA, Random)
  - H1.4: Contrastive FFN Neuron Pruning (CNP vs Fact-Top vs Random)

Strictly evaluates generalization to HELD-OUT unseen factual domains and HELD-OUT reasoning seeds!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.reasoning_suite import (
    build_abstract_reasoning_suite,
    build_syntax_control_suite,
)
from zkr.extraction.evaluator import build_default_eval_suites, run_full_diagnostic
from zkr.extraction.surgery import (
    WeightBackup,
    apply_attn_scale,
    apply_contrastive_neuron_pruning,
    apply_knp_projection,
    apply_mlp_scale,
    apply_mlp_svd,
    collect_contrastive_mlp_stats,
    get_transformer_layers,
    layer_band_indices,
)


def run_for_model(
    model_name: str,
    out_dir: Path,
    fast: bool = True,
    batch_size: int = 16,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    families: list | None = None,
    resume: bool = True,
):
    print(f"\n{'='*80}\nTRACK 1 EXPERIMENT: {model_name} (device={device}, dtype={dtype}, fast={fast}, families={families})\n{'='*80}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    num_layers = len(get_transformer_layers(model))
    print(f"Loaded in {time.time() - t0:.1f}s | layers={num_layers} | params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    suites = build_default_eval_suites(fast=fast)
    backup = WeightBackup(model)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "__")
    out_path = out_dir / f"exp1_{slug}.json"
    results = json.loads(out_path.read_text()) if (resume and out_path.exists()) else []
    done_tags = {r["tag"] for r in results}

    def want(family: str, tag: str) -> bool:
        if tag in done_tags:
            return False
        if families is not None and family not in families:
            return False
        return True

    def record(tag: str, family: str, meta: dict):
        ts = time.time()
        metrics = run_full_diagnostic(model, tokenizer, suites, batch_size=batch_size, device=device)
        elapsed = time.time() - ts
        row = {"model": model_name, "tag": tag, "family": family, "meta": meta, "elapsed_s": round(elapsed, 2), **metrics}
        results.append(row)
        done_tags.add(tag)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(
            f"[{tag:30s}] K_ho={metrics['K_heldout_bits']:+5.2f}b ({metrics['K_heldout_acc']*100:4.1f}%) | "
            f"R_abs={metrics['R_abs_acc']*100:4.1f}% | R_cf={metrics['R_cf_acc']*100:4.1f}% (lure={metrics['R_cf_lure_rate']*100:4.1f}%) | "
            f"Abst_AUROC={metrics['Abst_struct_auroc']:.2f} | Trap_AUROC={metrics['Trap_auroc']:.2f} (lure={metrics['Trap_lure_rate']*100:4.1f}%) | "
            f"Syn={metrics['Syntax_acc']*100:4.1f}% ({elapsed:.1f}s)"
        )
        return row

    # 0. Baseline
    if want("baseline", "baseline"):
        record("baseline", "baseline", {})

    # 1. H1.1: Layer-Band MLP Attenuation (+ Attention negative control)
    for band, alphas in [
        ("early", [0.5, 0.0]),
        ("mid", [0.5, 0.0]),
        ("late", [0.5, 0.0]),
        ("early_mid", [0.5, 0.2]),
        ("all", [0.6, 0.3]),
    ]:
        idxs = layer_band_indices(num_layers, band)
        for alpha in alphas:
            tag = f"mlp_scale_{band}_{alpha}"
            if want("mlp_scale", tag):
                backup.restore()
                apply_mlp_scale(model, idxs, alpha)
                record(tag, "mlp_scale", {"band": band, "alpha": alpha})

    for band in ["mid", "late"]:
        tag = f"attn_scale_{band}_0.2"
        if want("attn_control", tag):
            backup.restore()
            apply_attn_scale(model, layer_band_indices(num_layers, band), 0.2)
            record(tag, "attn_control", {"band": band, "alpha": 0.2})

    # 2. H1.2: LASER / SVD Rank Reduction vs Anti-SVD Control
    for keep_frac in [0.25, 0.10, 0.03]:
        tag = f"svd_top_all_{keep_frac}"
        if want("svd_top", tag):
            backup.restore()
            apply_mlp_svd(model, layer_band_indices(num_layers, "all"), keep_fraction=keep_frac, mode="top")
            record(tag, "svd_top", {"band": "all", "keep_frac": keep_frac})
    if want("svd_top", "svd_top_early_mid_0.10"):
        backup.restore()
        apply_mlp_svd(model, layer_band_indices(num_layers, "early_mid"), keep_fraction=0.10, mode="top")
        record("svd_top_early_mid_0.10", "svd_top", {"band": "early_mid", "keep_frac": 0.10})
    if want("svd_droptop", "svd_droptop_all_0.10"):
        backup.restore()
        apply_mlp_svd(model, layer_band_indices(num_layers, "all"), keep_fraction=0.90, mode="drop_top")
        record("svd_droptop_all_0.10", "svd_droptop", {"band": "all", "drop_frac": 0.10})

    # 3. Contrastive Surgeries (only collect stats if at least one KNP/CNP config is requested!)
    knp_configs = [
        ("whitened_knp", "all", 0.05),
        ("whitened_knp", "all", 0.15),
        ("whitened_knp", "all", 0.30),
        ("whitened_knp", "early_mid", 0.20),
        ("orth_knp", "all", 0.15),
        ("orth_knp", "all", 0.30),
        ("fact_pca", "all", 0.15),
        ("fact_pca", "all", 0.30),
        ("random", "all", 0.15),
        ("random", "all", 0.30),
    ]
    cnp_configs = [
        ("contrastive", "all", 0.15),
        ("contrastive", "all", 0.30),
        ("contrastive", "all", 0.50),
        ("contrastive", "early_mid", 0.35),
        ("fact_top", "all", 0.30),
        ("fact_top", "all", 0.50),
        ("random", "all", 0.30),
        ("random", "all", 0.50),
    ]
    need_stats = any(want(m, f"{m}_{b}_{ef}") for m, b, ef in knp_configs) or any(
        want(f"cnp_{m}", f"cnp_{m}_{b}_{pf}") for m, b, pf in cnp_configs
    )

    if need_stats:
        backup.restore()
        calib_facts = [p.prompt for p in get_probes_by_split("calib")]
        calib_reason_ex = build_abstract_reasoning_suite(seed=999, n_per_subtask=10)
        calib_syn = build_syntax_control_suite()[:15]
        calib_reason = [e.prompt for e in calib_reason_ex] + [s.good for s in calib_syn]
        print(f"\nCollecting contrastive MLP stats ({len(calib_facts)} calib facts vs {len(calib_reason)} calib reasoning+syntax prompts)...")
        t_stat = time.time()
        stats = collect_contrastive_mlp_stats(
            model, tokenizer, calib_facts, calib_reason, batch_size=batch_size, device=device, token_mode="last_k"
        )
        print(f"Stats collected in {time.time() - t_stat:.1f}s")

        for mode, band, ef in knp_configs:
            tag = f"{mode}_{band}_{ef}"
            if want(mode, tag):
                backup.restore()
                apply_knp_projection(model, stats, layer_band_indices(num_layers, band), erase_fraction=ef, mode=mode, reg=1e-2, seed=42)
                record(tag, mode, {"band": band, "erase_frac": ef})

        for mode, band, pf in cnp_configs:
            tag = f"cnp_{mode}_{band}_{pf}"
            if want(f"cnp_{mode}", tag):
                backup.restore()
                apply_contrastive_neuron_pruning(model, stats, layer_band_indices(num_layers, band), prune_fraction=pf, mode=mode, eps_rel=1e-2, seed=42)
                record(tag, f"cnp_{mode}", {"band": band, "prune_frac": pf})

    backup.restore()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} total rows -> {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct"])
    parser.add_argument("--out-dir", type=str, default="results/exp1")
    parser.add_argument("--full", action="store_true", help="Use full eval suite instead of fast subset")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--families", nargs="*", default=None, help="Optional subset of surgery families to run")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.dtype == "auto":
        dt = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    else:
        dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    out_dir = Path(args.out_dir)
    for m in args.models:
        run_for_model(
            m, out_dir, fast=not args.full, batch_size=args.batch_size,
            device=args.device, dtype=dt, families=args.families, resume=not args.no_resume
        )


if __name__ == "__main__":
    main()
