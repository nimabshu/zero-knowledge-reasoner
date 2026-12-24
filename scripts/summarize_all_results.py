#!/usr/bin/env python3
"""Parse all saved experiment JSONs and print clean markdown summary tables."""

from __future__ import annotations

import json
from pathlib import Path


def summarize():
    res = Path("results")

    # Exp 3: Track 2 Core Comparison
    p3 = res / "exp3" / "exp3_results.json"
    if p3.exists():
        d = json.loads(p3.read_text())
        print("\n## Track 2 — Experiment 3: De Novo Architecture Comparison")
        print(f"Exact O(d_e) Equivariance Max Diff: `{d['equivariance_max_diff']:.2e}`\n")
        print("| Model | Params | Closed K_bits (↓) | Closed K_acc (↓) | ID Acc (1-4h) | ID Triplet | CF Acc (↑) | CF Lure (↓) | Trap Abst (↑) | Trap Lure (↓) | Unseen OOV (↑) | OOD 5-7h (K=6→10) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in d["results"]:
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {r['K_closed_bits']:+.2f} | {r['K_closed_acc']*100:.1f}% | "
                f"{r['ID_acc']*100:.1f}% | {r['ID_triplet']*100:.1f}% | {r['CF_acc']*100:.1f}% | {r['CF_lure']*100:.1f}% | "
                f"{r['Trap_abst_acc']*100:.1f}% | {r['Trap_lure']*100:.1f}% | {r['Unseen_acc']*100:.1f}% | "
                f"{r['OOD_depth_Ktrain_acc']*100:.1f}% → {r['OOD_depth_Kextrap_acc']*100:.1f}% |"
            )

    # Exp 4: Stress Tests & Ablations
    p4 = res / "exp4" / "exp4_results.json"
    if p4.exists():
        d = json.loads(p4.read_text())
        print("\n## Track 2 — Experiment 4: SE-ELR-Equiv Ablations & Stress Tests")
        print("| Ablation | Unseen 1-4h | Triplet | Ans | Ins | Con | OOD 5-7h |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in d["ablations"]:
            print(
                f"| `{r['name']}` | {r['Unseen_acc']*100:.1f}% | {r['Unseen_triplet']*100:.1f}% | "
                f"{r['Unseen_ans']*100:.1f}% | {r['Unseen_ins']*100:.1f}% | {r['Unseen_con']*100:.1f}% | {r['OOD_5to7_acc']*100:.1f}% |"
            )
        print("\nAdversarial Topologies & Hard-Limit Probe:")
        for k, v in d["stress_s3_s5_adversarial"].items():
            print(f"- `{k}`: K=6 `{v['K6_acc']*100:.1f}%`, K=10 `{v['K10_acc']*100:.1f}%`")

    # Exp 6: Natural Language
    p6 = res / "exp6" / "exp6_nl_results.json"
    if p6.exists():
        rows = json.loads(p6.read_text())
        print("\n## Track 2 — Experiment 6: Natural-Language Varied Prose & Unseen Paraphrases")
        print("| Model | Params | Unseen Real Entities | Triplet | Unseen English Paraphrases | Triplet | OOD 5-6h (K=6→10) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {r['unseen_real_ent_acc']*100:.1f}% | {r['unseen_real_ent_triplet']*100:.1f}% | "
                f"{r['unseen_paraphrase_acc']*100:.1f}% | {r['unseen_paraphrase_triplet']*100:.1f}% | "
                f"{r['ood_5to6_K6_acc']*100:.1f}% → {r['ood_5to6_K10_acc']*100:.1f}% |"
            )

    # Exp 1: Track 1 Weight Surgeries
    for p1 in sorted((res / "exp1").glob("exp1_*.json")) if (res / "exp1").exists() else []:
        rows = json.loads(p1.read_text())
        print(f"\n## Track 1 — Experiment 1: Weight Surgeries ({p1.stem})")
        print("| Surgery | K_ho bits (↓) | K_ho acc (↓) | R_abs (↑) | R_cf (↑) | Abst AUROC (↑) | Trap AUROC (↑) | Syntax (↑) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['tag']}` | {r['K_heldout_bits']:+.2f} | {r['K_heldout_acc']*100:.1f}% | "
                f"{r['R_abs_acc']*100:.1f}% | {r['R_cf_acc']*100:.1f}% | {r['Abst_struct_auroc']:.2f} | "
                f"{r['Trap_auroc']:.2f} | {r['Syntax_acc']*100:.1f}% |"
            )

    # Exp 5: SWD-Flush vs Calib-Unlearn
    for p5 in sorted((res / "exp5").glob("exp5_*.json")) if (res / "exp5").exists() else []:
        rows = json.loads(p5.read_text())
        print(f"\n## Track 1 — Experiment 5: SWD-Flush vs Faithfulness-FT vs Calib-Unlearn ({p5.stem})")
        print("| Arm | ||W_down|| | K_cal bits | K_ho bits (↓) | K_ho acc | R_abs | R_cf | Abst AUROC | Trap AUROC | Syntax |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['arm']}` | {r.get('mlp_mean_frob', 0):.2f} | {r['K_calib_bits']:+.2f} | "
                f"{r['K_heldout_bits']:+.2f} | {r['K_heldout_acc']*100:.1f}% | {r['R_abs_acc']*100:.1f}% | "
                f"{r['R_cf_acc']*100:.1f}% | {r['Abst_struct_auroc']:.2f} | {r['Trap_auroc']:.2f} | {r['Syntax_acc']*100:.1f}% |"
            )


if __name__ == "__main__":
    summarize()
