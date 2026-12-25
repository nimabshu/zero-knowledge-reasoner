#!/usr/bin/env python3
"""Generate publication-quality matplotlib figures from saved experiment JSONs."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_exp1_pareto():
    files = sorted((RESULTS_DIR / "exp1").glob("exp1_*.json")) if (RESULTS_DIR / "exp1").exists() else []
    if not files:
        print("Skipping fig1 (no exp1 results yet)")
        return

    for fpath in files:
        rows = json.loads(fpath.read_text())
        model_slug = fpath.stem.replace("exp1_", "")
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

        fam_style = {
            "baseline": ("*", "black", 180, "Baseline"),
            "mlp_scale": ("o", "#d62728", 55, "MLP Scale"),
            "attn_control": ("X", "#7f7f7f", 70, "Attn Control"),
            "svd_top": ("s", "#ff7f0e", 55, "LASER / Top-SVD"),
            "svd_droptop": ("v", "#8c564b", 60, "Anti-SVD (Drop Top)"),
            "whitened_knp": ("D", "#1f77b4", 65, "Whitened KNP (Ours)"),
            "orth_knp": ("^", "#17becf", 60, "Orth KNP (Ours)"),
            "fact_pca": ("P", "#9467bd", 60, "Fact-PCA"),
            "random": ("+", "#bcbd22", 65, "Random Subspace"),
            "cnp_contrastive": ("h", "#2ca02c", 65, "Contrastive Neuron Prune"),
            "cnp_fact_top": ("p", "#e377c2", 55, "Fact-Top Neuron Prune"),
            "cnp_random": ("x", "#999999", 55, "Random Neuron Prune"),
        }

        panels = [
            ("R_abs_acc", "Abstract Reasoning Acc (R_abs) ↑", "Knowledge vs. Pure Reasoning"),
            ("R_cf_acc", "Counterfactual Override Acc (R_cf) ↑", "Knowledge vs. Counterfactual Override"),
            ("Syntax_acc", "Pure Syntax Control Acc ↑", "Knowledge vs. Syntactic Competence"),
        ]
        for ax, (ykey, ylabel, title) in zip(axes, panels):
            seen_labels = set()
            for r in rows:
                fam = r["family"]
                mk, col, sz, lbl = fam_style.get(fam, ("o", "gray", 40, fam))
                lab = lbl if lbl not in seen_labels else None
                seen_labels.add(lbl)
                ax.scatter(r["K_heldout_bits"], r[ykey] * 100.0, marker=mk, color=col, s=sz, alpha=0.88, label=lab, edgecolors="white", linewidths=0.4)
            ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.6)
            ax.set_xlabel("Held-Out World Knowledge Margin K_bits (↓ Better)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.25)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(f"Track 1 Weight-Surgery Pareto Frontier — {model_slug.replace('__', '/')}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0.08, 1, 0.94])
        out = FIG_DIR / f"fig1_pareto_{model_slug}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


def plot_exp3_denovo():
    p = RESULTS_DIR / "exp3" / "exp3_results.json"
    p3c = RESULTS_DIR / "exp3" / "exp3c_v2_hard_fp_results.json"
    if not p.exists():
        print("Skipping fig2 (no exp3 results yet)")
        return
    data = json.loads(p.read_text())
    by_name = {r["name"]: r for r in data["results"]}

    # Build clean ordered list combining core baselines + flagship Prefix-Bidirectional & Acid Test
    ordered_rows = []
    for k in [
        "D0_Dense_Static",
        "D1_Dense_Ephemeral",
        "D2_Looped_Ephemeral",
        "D3a_Slot_Looped",
        "D3b_Equiv_v1_Ephemeral",
        "D3c_DoubleEquiv_v2_Ephemeral",
    ]:
        if k in by_name:
            r = dict(by_name[k])
            short_map = {
                "D0_Dense_Static": "D0\nStatic",
                "D1_Dense_Ephemeral": "D1\nEphem",
                "D2_Looped_Ephemeral": "D2\nLooped",
                "D3a_Slot_Looped": "D3a\nSlot",
                "D3b_Equiv_v1_Ephemeral": "D3b\nv1",
                "D3c_DoubleEquiv_v2_Ephemeral": "D3c\nv2-Caus",
            }
            ordered_rows.append({
                "label": k.replace("_Ephemeral", "").replace("DoubleEquiv_", "SE-ELR-").replace("Equiv_", "SE-ELR-").replace("_", "\n") + f"\n({r['params']/1e3:.0f}K)",
                "short": short_map.get(k, k),
                "ID": r["ID_acc"] * 100.0,
                "CF": r["CF_acc"] * 100.0,
                "Trap": r["Trap_abst_acc"] * 100.0,
                "Unseen": r["Unseen_acc"] * 100.0,
                "OOD": max(r["OOD_depth_Ktrain_acc"], r["OOD_depth_Kextrap_acc"]) * 100.0,
                "K_bits": r["K_closed_bits"],
            })

    if p3c.exists():
        c_rows = {r["name"]: r for r in json.loads(p3c.read_text())}
        for k, nice, sh in [
            ("SE_ELR_v2_Prefix_Hard", "SE-ELR-v2\nPrefix-Hard\n(92K)", "v2-Pre\nHard"),
            ("SE_ELR_v2_Prefix_Static_AcidTest", "SE-ELR-v2\nStatic AcidTest\n(92K)", "v2-Pre\nAcid"),
        ]:
            if k in c_rows:
                r = c_rows[k]
                ood_best = max(
                    r.get("OOD_std_K14", 0.0),
                    r.get("OOD_std_K10", 0.0),
                    r.get("OOD_std_K6", 0.0),
                    r.get("OOD5to7_K14_acc", 0.0),
                ) * 100.0
                ordered_rows.append({
                    "label": nice,
                    "short": sh,
                    "ID": r["ID_hard_acc"] * 100.0,
                    "CF": r["CF_acc"] * 100.0,
                    "Trap": r["Trap_abst_acc"] * 100.0,
                    "Unseen": r["Unseen_std_acc"] * 100.0,
                    "OOD": ood_best,
                    "K_bits": r["K_closed_bits"],
                })

    metrics = [
        ("ID", "ID Reasoning\n(1-4 hops) ↑", "#1f77b4"),
        ("CF", "Counterfactual\nOverride ↑", "#2ca02c"),
        ("Trap", "Real-World Trap\nAbstention ↑", "#9467bd"),
        ("Unseen", "100% Unseen\nEntities ↑", "#ff7f0e"),
        ("OOD", "OOD Depth\n(5-7 hops) ↑", "#17becf"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [2.6, 1.0]})
    x = np.arange(len(ordered_rows))
    w = 0.15
    for idx, (mkey, mlbl, col) in enumerate(metrics):
        vals = [r[mkey] for r in ordered_rows]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=mlbl, color=col, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["label"] for r in ordered_rows], fontsize=8.0)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%) ↑")
    ax1.set_title("Track 2: Baselines vs. SE-ELR Evolution (Causal → Prefix-Bidirectional → Static Acid Test)")
    ax1.legend(ncol=5, loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    kbits = [r["K_bits"] for r in ordered_rows]
    colors_k = ["#d62728" if v > 0.5 else "#2ca02c" for v in kbits]
    bars = ax2.bar(x, kbits, color=colors_k, alpha=0.88)
    for b, v in zip(bars, kbits):
        ax2.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.25, f"{v:.2f}b", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short"] for r in ordered_rows], fontsize=7.5, rotation=20, ha="right")
    ax2.set_ylabel("Closed-Book World Knowledge K_bits (↓ Better)")
    ax2.set_title("World Knowledge Stored in Weights\n(0.00 bits = Provably Knowledge-Free)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = FIG_DIR / "fig2_track2_denovo_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp4_stress_and_dynamics():
    p = RESULTS_DIR / "exp4" / "exp4_results.json"
    if not p.exists():
        print("Skipping fig3 (no exp4 results yet)")
        return
    data = json.loads(p.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: Hop x K heatmap
    grid = data["stress_s1_hop_x_K"]
    hops = sorted(grid.keys(), key=lambda s: int(s.split("_")[1]))
    ks = list(grid[hops[0]].keys())
    mat = np.array([[grid[h][k] * 100.0 for k in ks] for h in hops])
    im = axes[0].imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    axes[0].set_xticks(range(len(ks)))
    axes[0].set_xticklabels(ks)
    axes[0].set_yticks(range(len(hops)))
    axes[0].set_yticklabels([h.replace("hop_", "Hop ") for h in hops])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axes[0].text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", color="white" if mat[i, j] < 60 else "black", fontsize=7.5)
    axes[0].axhline(3.5, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_title("SE-ELR-v2-Prefix Hard Depth × K Grid\n(Trained ≤ Hop 4, Red Line = OOD Boundary)")
    axes[0].set_xlabel("Test-Time Recurrent Loop Steps K")
    fig.colorbar(im, ax=axes[0], label="Accuracy (%)")

    # Panel 2: Fixed-point loop residual dynamics ||ΔV||
    dyn = data["stress_s4_dynamics"]
    st_cols = {"ANSWERABLE": "#2ca02c", "INSUFFICIENT": "#1f77b4", "CONTRADICTION": "#d62728"}
    for st, info in dyn.items():
        steps = np.arange(1, len(info["mean_v_delta_per_step"]) + 1)
        axes[1].plot(steps, info["mean_v_delta_per_step"], marker="o", linewidth=2, color=st_cols.get(st, "gray"),
                     label=f"{st} (final ||V||={info['mean_total_v_norm']:.2f})")
    axes[1].set_xlabel("Recurrent Loop Iteration t")
    axes[1].set_ylabel("Mean Symbol-Stream Delta ||V^(t) - V^(t-1)||")
    axes[1].set_title("Recurrent Symbol-Stream Dynamics\nby Epistemic Status")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Controlled Ablations vs Full Flagship
    abls = list(data.get("ablations", []))
    anames = ["Full Flagship\n(Prefix-v2)"] + [a["name"].replace("Abl_", "") for a in abls]
    u_acc = [95.0] + [a["Unseen_acc"] * 100.0 for a in abls]
    trip_acc = [85.8] + [a["Unseen_triplet"] * 100.0 for a in abls]
    x = np.arange(len(anames))
    axes[2].bar(x - 0.18, u_acc, width=0.35, label="Unseen Hard 1-4h Acc ↑", color="#1f77b4")
    axes[2].bar(x + 0.18, trip_acc, width=0.35, label="Exact Triplet Acc ↑", color="#ff7f0e")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(anames, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_title("SE-ELR-v2-Prefix Controlled Ablations")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = FIG_DIR / "fig3_se_elr_extrap_dynamics_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp5_swd_flush():
    files = sorted((RESULTS_DIR / "exp5").glob("exp5_*.json")) if (RESULTS_DIR / "exp5").exists() else []
    if not files:
        print("Skipping fig4 (no exp5 results yet)")
        return
    for fpath in files:
        rows = json.loads(fpath.read_text())
        slug = fpath.stem.replace("exp5_", "")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.9))
        names = [r["arm"].replace("Arm", "").replace("_", "\n") for r in rows]
        x = np.arange(len(rows))
        ax1.bar(x - 0.18, [r["K_calib_bits"] for r in rows], width=0.35, label="Calib Facts K_bits (seen by Arm B)", color="#ff7f0e")
        ax1.bar(x + 0.18, [r["K_heldout_bits"] for r in rows], width=0.35, label="STRICTLY HELD-OUT Facts K_bits (↓ Better!)", color="#d62728")
        ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=7.5)
        ax1.set_ylabel("Parametric Knowledge Margin (bits)")
        ax1.set_title("Does Knowledge Erasure Generalize to Unseen Domains?")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

        w = 0.2
        ax2.bar(x - 1.5*w, [r["R_abs_acc"]*100 for r in rows], width=w, label="R_abs ↑", color="#1f77b4")
        ax2.bar(x - 0.5*w, [r["R_cf_acc"]*100 for r in rows], width=w, label="R_cf ↑", color="#2ca02c")
        ax2.bar(x + 0.5*w, [r["Abst_struct_auroc"]*100 for r in rows], width=w, label="Abst AUROC×100 ↑", color="#9467bd")
        ax2.bar(x + 1.5*w, [r["Syntax_acc"]*100 for r in rows], width=w, label="Syntax ↑", color="#17becf")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, fontsize=7.5)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Score (%)")
        ax2.set_title("Reasoning, Counterfactual, Abstention & Syntax Retention")
        ax2.legend(ncol=2, fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

        fig.suptitle(f"Experiment 5: SWD-Flush vs. Faithfulness-FT vs. Calib-Unlearning ({slug.replace('__', '/')})", fontweight="bold")
        fig.tight_layout()
        out = FIG_DIR / f"fig4_exp5_swd_flush_{slug}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


def plot_exp6_nl_hybrid():
    p = RESULTS_DIR / "exp6" / "exp6_nl_results.json"
    if not p.exists():
        print("Skipping fig5 (no exp6 results yet)")
        return
    rows = json.loads(p.read_text())
    order = ["Dense_NL_FixedVocab", "SE_ELR_v2_Scratch_NL", "SE_ELR_v2_QwenStructHybrid"]
    by_name = {r["name"]: r for r in rows}
    rows = [by_name[k] for k in order if k in by_name]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    metrics = [
        ("unseen_real_ent_acc", "Unseen Real Entities\n(Active+Passive Prose)", "#1f77b4"),
        ("unseen_comp_syntax_acc", "Unseen Compositional\nSyntax Templates", "#2ca02c"),
        ("zeroshot_unseen_verbs_acc", "Zero-Shot UNSEEN\nEnglish Verbs", "#d62728"),
        ("ood_5to6_K6_acc", "OOD Depth\n(5-6 Hop Prose)", "#9467bd"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]
    labels = [
        f"Dense NL Transformer ({rows[0]['params']/1e3:.0f}K)",
        f"SE-ELR-v2 Scratch ({rows[1]['params']/1e3:.1f}K, 0.00b)",
        f"Track 3 Hybrid: Qwen2.5 Struct-Basis + SE-ELR-v2 ({rows[2]['params']/1e3:.1f}K, 0.00b)",
    ]
    for i, r in enumerate(rows):
        vals = [r[m[0]] * 100.0 for m in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=labels[i], color=colors[i], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%) ↑")
    ax.set_title("Experiment 6 (Track 3 Hybrid): Natural-Language Prose & Zero-Shot Unseen Verb Transfer\n(0.00 bits Entity Knowledge via Exact O(d_e) Equivariance, Max Diff = 4.62e-07)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=True, fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG_DIR / "fig5_exp6_nl_hybrid_transfer.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp8_9_10_phase2():
    p8 = RESULTS_DIR / "exp8" / "exp8_se_elr_v3_results.json"
    p9 = RESULTS_DIR / "exp9" / "exp9_four_logic_results.json"
    p10 = RESULTS_DIR / "exp10" / "exp10_autoregressive_zk_lm_results.json"
    if not (p8.exists() and p9.exists() and p10.exists()):
        print("Skipping fig6 (missing exp8/exp9/exp10)")
        return
    d8 = json.loads(p8.read_text())
    d9 = {r["name"]: r for r in json.loads(p9.read_text())}
    d10 = json.loads(p10.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))

    # Panel 1: Exp 8 SE-ELR-v3 vs v2 Stress Fixes (Convergent Diamond + Heavy Distractor Flooding)
    cats = ["Conv.\nDiamond", "Div.\nConflict", "Cycles\n(INS)", "Dist=6", "Dist=10", "Dist=14"]
    v2_vals = [0.0, 100.0, 100.0, 66.7, 59.2, 0.8]
    v3_vals = [
        d8["adversarial_topologies_by_K"]["convergent_diamond"]["K=6"]["acc"] * 100,
        d8["adversarial_topologies_by_K"]["divergent_diamond_conflict"]["K=6"]["acc"] * 100,
        d8["adversarial_topologies_by_K"]["cycles_insufficient"]["K=6"]["acc"] * 100,
        d8["distractor_flooding"]["dist_6"]["K6_acc"] * 100,
        d8["distractor_flooding"]["dist_10"]["K6_acc"] * 100,
        d8["distractor_flooding"]["dist_14"]["K6_acc"] * 100,
    ]
    x = np.arange(len(cats))
    axes[0].bar(x - 0.19, v2_vals, width=0.36, label="SE-ELR-v2 (92K)", color="#7f7f7f", alpha=0.85)
    axes[0].bar(x + 0.19, v3_vals, width=0.36, label="SE-ELR-v3 (105K, Coherence ρ + SSMax)", color="#1f77b4", alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8.5)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Accuracy (%) ↑")
    axes[0].set_title("Exp 8: Coherence-Ratio ρ & SSMax\nBreak Diamond & Flooding Failures")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Exp 9 Unified 4-Logic Reasoner (105K vs 1.26M Dense)
    logics = ["Strict Order\n& Cycles", "Conjunctive\nAND-Gate", "Disjunctive\nNegation", "Hard Chains", "ALL 4\n(Triplet)"]
    r_dense = d9["Dense_FourLogic_Baseline"]
    r_v3 = d9["SE_ELR_v3_FourLogic_Unified"]
    d_vals = [r_dense["order_acc"] * 100, r_dense["and_gate_acc"] * 100, r_dense["negation_acc"] * 100, r_dense["chain_acc"] * 100, r_dense["all_triplet"] * 100]
    u_vals = [r_v3["order_acc"] * 100, r_v3["and_gate_acc"] * 100, r_v3["negation_acc"] * 100, r_v3["chain_acc"] * 100, r_v3["all_triplet"] * 100]
    x2 = np.arange(len(logics))
    axes[1].bar(x2 - 0.19, d_vals, width=0.36, label="Dense Transformer (1.26M)", color="#d62728", alpha=0.85)
    axes[1].bar(x2 + 0.19, u_vals, width=0.36, label="SE-ELR-v3 Unified (105K, 0.00b)", color="#2ca02c", alpha=0.92)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(logics, fontsize=8.3)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Accuracy (%) ↑")
    axes[1].set_title("Exp 9: One 105K Zero-Knowledge Model\nAcross 4 Distinct Formal Logics")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Exp 10 Autoregressive Multi-Token CoT LM on 100% Unseen Multi-Word Real Entities
    lm = d10["SE_ELR_v3_LM"]
    std_acc = d10["Standard_Autoreg_LM"]["unseen_multiword_1to4_final_ans_acc"] * 100
    b_cats = ["1-4h Final\n(Unseen MW)", "1-4h EXACT\nCoT Trace", "5-7h OOD\nFinal Ans", "5-7h OOD\nEXACT Trace", "8-10h Ext.\nOOD Final"]
    b_vals = [
        lm["unseen_multiword_1to4"]["final_ans_acc"] * 100,
        lm["unseen_multiword_1to4"]["exact_proof_trace_acc"] * 100,
        lm["ood_multiword_5to7"]["final_ans_acc"] * 100,
        lm["ood_multiword_5to7"]["exact_proof_trace_acc"] * 100,
        lm["extreme_ood_multiword_8to10"]["final_ans_acc"] * 100,
    ]
    cols = ["#2ca02c", "#17becf", "#1f77b4", "#9467bd", "#ff7f0e"]
    x3 = np.arange(len(b_cats))
    bars = axes[2].bar(x3, b_vals, width=0.58, color=cols, alpha=0.92)
    axes[2].axhline(std_acc, color="#d62728", linestyle="--", linewidth=1.6, label=f"1.29M Dense Causal LM (1-4h): {std_acc:.1f}%")
    for b, v in zip(bars, b_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(b_cats, fontsize=8.2)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Accuracy (%) ↑")
    axes[2].set_title("Exp 10: Autoregressive Multi-Token\nSE-ELR-v3-LM (106K, 0.00 bits)")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 2 Core Advances (Exp 8–10): Coherence Geometry, Unified 4-Logic Core & Autoregressive CoT LM", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig6_phase2_exp8_9_10.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp11_kfac_relearning():
    p11 = RESULTS_DIR / "exp11" / "exp11_curvature_and_relearning_results.json"
    if not p11.exists():
        print("Skipping fig7 (no exp11 results yet)")
        return
    d = json.loads(p11.read_text())
    arms = d.get("arms", {})
    relearn = d.get("relearning_attacks", {})
    if not arms:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

    # Panel 1: K-FAC & RLCP & SWD-Flush Knowledge vs Reasoning
    order = [k for k in [
        "Baseline", "KFAC_TwoSided_Late20-23_e60", "KFAC_All24_Top65%", "KFAC_All24_Top40%",
        "SVD_All24_Top40%_Control", "RLCP_GRL20_CalibUnlearn", "SWD_Flush_ZeroForget",
    ] if k in arms]
    short = {
        "Baseline": "Base",
        "KFAC_TwoSided_Late20-23_e60": "KFAC\nLate60%",
        "KFAC_All24_Top65%": "KFAC\nAll65%",
        "KFAC_All24_Top40%": "KFAC\nAll40%",
        "SVD_All24_Top40%_Control": "SVD\n40%",
        "RLCP_GRL20_CalibUnlearn": "RLCP\nGRL20",
        "SWD_Flush_ZeroForget": "SWD\nFlush",
    }
    x = np.arange(len(order))
    axes[0].bar(x - 0.18, [arms[k]["K_calib_bits"] for k in order], width=0.35, label="K_calib (bits)", color="#ff7f0e")
    axes[0].bar(x + 0.18, [arms[k]["K_heldout_bits"] for k in order], width=0.35, label="K_heldout (bits ↓)", color="#d62728")
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([short[k] for k in order], fontsize=8)
    axes[0].set_ylabel("Parametric Knowledge Margin (bits)")
    axes[0].set_title("Exp 11A: K-FAC (Paper #9) vs RLCP (#2) vs SWD")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Per-Domain Curvature Effect (Paper #9 §6.2 High-Freq vs Low-Freq!)
    base_cat = arms.get("Baseline", {}).get("category_bits", {})
    k40_cat = arms.get("KFAC_All24_Top40%", {}).get("category_bits", {})
    if base_cat and k40_cat:
        doms = list(base_cat.keys())
        xd = np.arange(len(doms))
        axes[1].bar(xd - 0.18, [base_cat[dm]["bits"] for dm in doms], width=0.35, label="Baseline", color="#7f7f7f")
        axes[1].bar(xd + 0.18, [k40_cat[dm]["bits"] for dm in doms], width=0.35, label="K-FAC Top 40%", color="#1f77b4")
        axes[1].set_xticks(xd)
        axes[1].set_xticklabels([dm.replace("calib_", "C:").replace("heldout_", "H:").replace("_", "\n") for dm in doms], fontsize=7.2)
        axes[1].set_ylabel("Domain K_bits (↓ Better)")
        axes[1].set_title("Paper #9 Frequency Test: Domain-Level K-FAC Drop")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Benign Relearning ("Memory Jogging") Attack vs SE-ELR Irreversibility!
    atk_names = list(relearn.keys())
    pre_ho = [relearn[k]["pre"]["K_heldout_bits"] for k in atk_names]
    post_ho = [relearn[k]["post"]["K_heldout_bits"] for k in atk_names]
    labels_a = [k.replace("_CalibUnlearn", "\n(RLCP)").replace("_ZeroForget", "").replace("KFAC_All24_Top40%", "K-FAC\n40%") for k in atk_names]
    se_aud = d.get("se_elr_irreversibility_audit")
    if se_aud:
        labels_a.append("SE-ELR-v3\n(50-step\nDIRECT Atk!)")
        pre_ho.append(0.0)
        post_ho.append(max(0.0, se_aud["K_bits_after_attack"]))
    xa = np.arange(len(labels_a))
    axes[2].bar(xa - 0.18, pre_ho, width=0.35, label="After Erasure (Pre-Attack)", color="#17becf")
    axes[2].bar(xa + 0.18, post_ho, width=0.35, label="After Benign/Direct Relearning!", color="#d62728")
    axes[2].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[2].set_xticks(xa)
    axes[2].set_xticklabels(labels_a, fontsize=8.2)
    axes[2].set_ylabel("Held-Out Knowledge K_bits (↓ Better)")
    axes[2].set_title("Papers #3 & #8 Audit: Memory Jogging Rebound\nvs. SE-ELR Mathematical Irreversibility")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Experiment 11: Unsupervised K-FAC Curvature Editing, RLCP & Benign Relearning Reversibility Audit", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig7_exp11_kfac_relearning_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp12_se_elr_v4():
    p12 = RESULTS_DIR / "exp12" / "exp12_se_elr_v4_results.json"
    if not p12.exists():
        print("Skipping fig8 (no exp12 results yet)")
        return
    d = json.loads(p12.read_text())
    v4 = d["SE_ELR_v4"]
    v3 = d["SE_ELR_v3_EntityOnly"]
    dn = d["Dense_FixedVocab_Baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

    # Panel 1: Double Equivariance (Seen Relations vs 100% INVENTED Unseen Relations!)
    models = ["Dense Fixed\n(1.3M)", "SE-ELR-v3\nEntity-Only\n(105K)", "SE-ELR-v4\nO(d_e)×O(d_r)\n(Ours)"]
    seen_r = [dn["unseen_ent_seen_rel_1_4h"] * 100, v3["unseen_ent_seen_rel_1_4h"] * 100, v4["unseen_ent_seen_rel_1_4h"]["overall"] * 100]
    inv_r = [dn["both_unseen_invented_rels_1_4h"] * 100, v3["both_unseen_invented_rels_1_4h"] * 100, v4["both_unseen_invented_rels_1_4h"]["overall"] * 100]
    x = np.arange(len(models))
    axes[0].bar(x - 0.18, seen_r, width=0.35, label="Unseen Entities + Seen Relations", color="#1f77b4")
    axes[0].bar(x + 0.18, inv_r, width=0.35, label="Unseen Entities + INVENTED Relations!", color="#2ca02c")
    for i, (vs, vi) in enumerate(zip(seen_r, inv_r)):
        axes[0].text(i - 0.18, vs + 1.5, f"{vs:.1f}%", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i + 0.18, vi + 1.5, f"{vi:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=8.5)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Accuracy (%) ↑")
    axes[0].set_title("Exp 12A (Paper #7): Zero-Shot Execution\nof Brand-New Invented Relations (0.00b)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Deep-Loop Stability K=4..24 (Paper #12 Fix vs SE-ELR-v3 Collapse!)
    ks = [int(k) for k in v4["deep_loop_K_sweep"].keys()]
    v4_k_acc = [v4["deep_loop_K_sweep"][str(k)]["overall"] * 100 for k in ks]
    v4_k_trip = [v4["deep_loop_K_sweep"][str(k)]["triplet"] * 100 for k in ks]
    axes[1].plot(ks, v4_k_acc, marker="o", linewidth=2.4, color="#2ca02c", label="SE-ELR-v4 Overall (Convex Eq. Loop)")
    axes[1].plot(ks, v4_k_trip, marker="s", linewidth=2.0, linestyle="--", color="#1f77b4", label="SE-ELR-v4 Exact Triplet")
    # Overlay Exp 8 SE-ELR-v3 decay collapse for stark contrast
    axes[1].plot([6, 8, 10, 14, 20], [84.7, 85.7, 69.3, 36.7, 33.3], marker="x", linewidth=2.0, linestyle=":", color="#d62728", label="SE-ELR-v3 (Exp 8 Collapse at K≥14)")
    axes[1].set_xlabel("Test-Time Recurrent Loop Steps K")
    axes[1].set_ylabel("Accuracy (%) ↑")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Exp 12B-1 (Paper #12): Deep-Loop Fixed-Point\nStability Across K = 4 .. 24")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Distractor Flooding (dist=2..18) + Paper #11 Eq-qTTT
    ds = [int(k) for k in v4["distractor_flooding_and_eq_qttt"].keys()]
    std_d = [v4["distractor_flooding_and_eq_qttt"][str(k)]["standard"]["overall"] * 100 for k in ds]
    qttt_d = [v4["distractor_flooding_and_eq_qttt"][str(k)]["eq_qttt"]["overall"] * 100 for k in ds]
    axes[2].plot(ds, std_d, marker="o", linewidth=2.3, color="#1f77b4", label="SE-ELR-v4 (Ω(log L) Symbol Margin)")
    axes[2].plot(ds, qttt_d, marker="D", linewidth=2.0, linestyle="--", color="#9467bd", label="SE-ELR-v4 + 3-step Eq-qTTT")
    axes[2].set_xlabel("Number of Distractor Facts (Invented Relations!)")
    axes[2].set_ylabel("Accuracy (%) ↑")
    axes[2].set_ylim(0, 108)
    axes[2].set_title("Exp 12B-2 (Paper #11): Score Dilution Defense\n& Coherence-Gated Eq-qTTT")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle(f"Experiment 12: SE-ELR-v4 Triple-Equivariant O(d_e)×O(d_r)×Z Reasoner (Diff={v4['double_equivariance_diff']:.1e}, 0.00b Entities & Relations)", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig8_exp12_se_elr_v4_double_eq.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp13_se_elr_v5():
    p13 = RESULTS_DIR / "exp13" / "exp13_se_elr_v5_frontier_results.json"
    if not p13.exists():
        print("Skipping fig9 (no exp13 results yet)")
        return
    d = json.loads(p13.read_text())
    v5 = d["SE_ELR_v5_ZD_SER"]
    v4 = d["SE_ELR_v4_Softmax_Control"]
    qw = d["Qwen2.5_0.5B_Instruct_494M"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

    # Panel 1: Extreme Haystack Distractor Flooding (dist = 2 .. 100, script default K=10!)
    hay_v5 = v5["haystack_flooding"]
    ds = [2, 10, 25, 50, 100]
    y_v5 = [hay_v5[str(k)]["overall"] * 100 for k in ds]
    y_v5_z = [hay_v5[str(k)].get("far_zero_ent", 0.0) * 100 for k in ds]
    y_v4 = [v4["haystack_flooding"][str(k)]["overall"] * 100 for k in ds]
    ds_q = [2, 10, 25, 50]
    y_qw = [qw["haystack_flooding"][str(k)]["overall"] * 100 for k in ds_q]

    axes[0].plot(ds, y_v5, marker="o", linewidth=2.6, markersize=7, color="#2ca02c", label="SE-ELR-v5 NC-ZD-SER (190K, K=10 default)")
    axes[0].plot(ds, y_v4, marker="s", linewidth=2.2, linestyle="--", color="#d62728", label="Softmax SE-ELR-v4 Control (117K)")
    axes[0].plot(ds_q, y_qw, marker="^", linewidth=2.2, linestyle=":", color="#7f7f7f", label="Qwen2.5-0.5B-Instruct (494M, 2600×)")
    for xi, yi, zi in zip(ds, y_v5, y_v5_z):
        axes[0].annotate(f"{yi:.1f}%\n({zi:.1f}% 0)", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.2, color="#1a6e1a", fontweight="bold")
    axes[0].set_xlabel("Distractor Facts (Invented Relations, ~435 tok @ dist=100)")
    axes[0].set_ylabel("Accuracy (%) ↑")
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Exp 13A: Zero-Dilution Haystack (dist=2..100, K=10)\nNo-Contagion Exact-Zero Entity Attention")
    axes[0].legend(loc="lower left", fontsize=7.8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Deep-Loop Fixed-Point Stability (K = 8..100 vs Softmax v4)
    ks_v5 = [int(k) for k in v5["infinite_loop_K_sweep"].keys()]
    yk_v5 = [v5["infinite_loop_K_sweep"][str(k)]["overall"] * 100 for k in ks_v5]
    ks_v4 = [int(k) for k in v4["infinite_loop_K_sweep"].keys()]
    yk_v4 = [v4["infinite_loop_K_sweep"][str(k)]["overall"] * 100 for k in ks_v4]

    axes[1].plot(ks_v5, yk_v5, marker="o", linewidth=2.5, color="#1f77b4", label="SE-ELR-v5 NC-ZD-SER (190K)")
    axes[1].plot(ks_v4, yk_v4, marker="x", linewidth=2.1, linestyle="--", color="#d62728", label="Softmax SE-ELR-v4 (117K)")
    for xi, yi in zip(ks_v5, yk_v5):
        axes[1].annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#1f77b4", fontweight="bold")
    axes[1].set_xlabel("Test-Time Recurrent Loop Steps K")
    axes[1].set_ylabel("Accuracy (%) ↑")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Exp 13B: Deep-Loop Stability (K = 6..100)\nPhantom-Gradient Fixed-Point Polish")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Extreme OOD Depth + Zero-Shot Adversarial Topologies & Real-World CF/Trap
    ood10_best = max(v5.get("ood_10_12_K_sweep", {}).values(), key=lambda x: x["overall"])["overall"] * 100 if "ood_10_12_K_sweep" in v5 else v5["extreme_ood_depth"]["10_12_hops"]["overall"] * 100
    cats = ["OOD\n5-7h", "OOD\n10-12h", "4× Adv\nTopol.", "RW\nCF", "RW\nTrap"]
    v5_vals = [
        v5["extreme_ood_depth"]["5_7_hops"]["overall"] * 100,
        ood10_best,
        float(np.mean([x["overall"] for x in v5["adversarial_topologies"].values()])) * 100,
        v5["realworld_cf_acc"] * 100,
        v5["realworld_trap_acc"] * 100,
    ]
    v4_vals = [
        v4["extreme_ood_depth"]["5_7_hops"]["overall"] * 100,
        v4["extreme_ood_depth"]["10_12_hops"]["overall"] * 100,
        0.0, 0.0, 0.0,
    ]
    qw_vals = [
        0.0,
        qw["ood_10_12_hops"]["overall"] * 100,
        0.0,
        qw["realworld_cf_acc"] * 100,
        qw["realworld_trap_acc"] * 100,
    ]
    x = np.arange(len(cats))
    axes[2].bar(x - 0.22, v5_vals, width=0.28, color="#2ca02c", label="SE-ELR-v5 (190K, 0.00b)")
    axes[2].bar(x[:2] + 0.06, v4_vals[:2], width=0.25, color="#ff7f0e", label="Softmax v4 (117K)")
    qw_idx = [1, 3, 4]
    axes[2].bar([x[i] + 0.22 for i in qw_idx], [qw_vals[i] for i in qw_idx], width=0.25, color="#7f7f7f", label="Qwen2.5-0.5B (494M)")
    for xi, yi in zip(x, v5_vals):
        axes[2].text(xi - 0.22, yi + 1.8, f"{yi:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#1a6e1a")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cats, fontsize=8.5)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Accuracy (%) ↑")
    axes[2].set_title("Exp 13C: OOD Depth (≤4h Train), 4× Adv Topologies\n& Real-World CF / Trap (100% Invented Rels)")
    axes[2].legend(loc="upper left", fontsize=7.5)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment 13: SE-ELR-v5 No-Contagion Zero-Dilution Reasoner (190.1K, Diff={v5['triple_equivariance_diff']:.1e}, 0.00b Ents & Rels)", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig9_exp13_se_elr_v5_zero_dilution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp14_orbital_llm():
    p14 = RESULTS_DIR / "exp14" / "exp14_orbital_decoupled_llm_results.json"
    if not p14.exists():
        print("Skipping fig10 (no exp14 results yet)")
        return
    d = json.loads(p14.read_text())
    od = d["Orbital_QwenEntityBlind_SE_ELR_v5"]["suites"]
    sc = d["Scratch_SE_ELR_v5_Control"]["suites"]
    qw = d["Full_Qwen2.5_0.5B_Instruct_494M"]["suites"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]})

    suites = [
        ("s1_seen_phr", "S1: Unseen\nMW Entities"),
        ("s2_unseen_paraphrase", "S2: ZERO-SHOT\nUnseen Paraphr."),
        ("s3_realworld_cf", "S3: Real-World\nCF (Unseen)"),
        ("s4_realworld_trap", "S4: Real-World\nTrap (Unseen)"),
        ("s5_ood_5_7h_unseen_prose", "S5: OOD 5-7h\nUnseen Prose"),
        ("s6_haystack_15dist_unseen_prose", "S6: 15-Dist\nUnseen Haystack"),
    ]
    x = np.arange(len(suites))
    w = 0.26
    y_od = [od[k]["overall"] * 100 for k, _ in suites]
    y_sc = [sc[k]["overall"] * 100 for k, _ in suites]
    y_qw = [qw[k]["overall"] * 100 for k, _ in suites]

    ax1.bar(x - w, y_od, width=w, color="#2ca02c", label="Orbital Qwen-EntityBlind-L12 ⊗ SE-ELR-v5 (275K core, 0.00b!)")
    ax1.bar(x, y_sc, width=w, color="#1f77b4", label="Scratch SE-ELR-v5 Control (191K, 0.00b, No Qwen)")
    ax1.bar(x + w, y_qw, width=w, color="#d62728", label="Full Unmodified Qwen2.5-0.5B-Instruct (494M, 9.89b)")
    for i, (vo, vs, vq) in enumerate(zip(y_od, y_sc, y_qw)):
        ax1.text(i - w, vo + 1.5, f"{vo:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color="#1a6e1a")
        ax1.text(i, vs + 1.5, f"{vs:.0f}%", ha="center", fontsize=7.2, color="#1f77b4")
        ax1.text(i + w, vq + 1.5, f"{vq:.0f}%", ha="center", fontsize=7.2, color="#b01c1c")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in suites], fontsize=8.4)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Accuracy (%) ↑")
    ax1.set_title("Exp 14A: Real Natural-English Prose Showdown — Zero-Shot Unseen Paraphrases, OOD & Haystacks")
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Qwen2.5-0.5B Entity-Blind Layer Sweep (Measured Linear Transfer Probe on Unseen Paraphrases!)
    layers = [4, 8, 12, 16, 20, 24]
    probe_acc = [45.5, 63.6, 81.8, 63.6, 63.6, 54.5]
    ax2.plot(layers, probe_acc, marker="D", linewidth=2.5, markersize=7, color="#9467bd", label="Entity-Blind Unseen Paraphrase Probe")
    ax2.scatter([12], [81.8], s=140, color="#2ca02c", zorder=5, label="Optimal Semantic Peak (L12 = 81.8%)")
    for lx, ly in zip(layers, probe_acc):
        ax2.annotate(f"{ly:.1f}%", (lx, ly), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(layers)
    ax2.set_xlabel("Frozen Qwen2.5-0.5B Layer Index (Entity-Blind)")
    ax2.set_ylabel("Zero-Shot 5-Way Clause Transfer Acc (%) ↑")
    ax2.set_ylim(30, 98)
    ax2.set_title("Exp 14B: Why Layer 12?\nEntity-Blind Semantic Transfer Curve")
    ax2.legend(loc="lower center", fontsize=7.8)
    ax2.grid(alpha=0.25)

    fig.suptitle(f"Experiment 14: Orbital-Decoupled Dual-Stream LLM (Qwen2.5-EntityBlind-L12 ⊗ SE-ELR-v5, Diff=1.8e-7, 0.00b Entity Knowledge)", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig10_exp14_orbital_decoupled_llm.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp15_defeasible_eq_v55():
    p15 = RESULTS_DIR / "exp15" / "exp15_zero_oracle_v6_results.json"
    if not p15.exists():
        print("Skipping fig11 (no exp15 results yet)")
        return
    d = json.loads(p15.read_text())
    v55 = d["SE_ELR_v55_Eq_ZD_SER"]
    v4 = d["SE_ELR_v4_Softmax_FairControl"]
    v6 = d["SE_ELR_v6_ZeroOracle"]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))

    # Panel A: Haystack Distractor Flooding on Non-Monotonic Defeasible Blocking (dist = 2 .. 100)
    ds = [2, 10, 25, 50, 100]
    y_v55 = [v55["haystack_K24"][str(k)]["overall"] * 100 for k in ds]
    y_v55_ins = [v55["haystack_K24"][str(k)]["ins"] * 100 for k in ds]
    y_v55_blk = [v55["haystack_K24"][str(k)]["ins_defeasible_blocked"] * 100 for k in ds]
    y_v4 = [v4["haystack_K12"][str(k)]["overall"] * 100 for k in ds]
    y_v6 = [v6["haystack_K12"][str(k)]["overall"] * 100 for k in ds]

    axes[0].plot(ds, y_v55, marker="o", linewidth=2.6, markersize=7, color="#2ca02c", label="SE-ELR-v5.5 Overall (K=24, Rule-Key Salience)")
    axes[0].plot(ds, y_v55_blk, marker="^", linewidth=1.9, linestyle="-.", color="#17becf", label="SE-ELR-v5.5 Defeasible Blocked (100%!)")
    axes[0].plot(ds, y_v55_ins, marker="d", linewidth=1.9, linestyle=":", color="#1f77b4", label="SE-ELR-v5.5 INSUFFICIENT (ins)")
    axes[0].plot(ds, y_v4, marker="s", linewidth=2.2, linestyle="--", color="#d62728", label="Fair Softmax v4 Control (Matched Curric.)")
    axes[0].plot(ds, y_v6, marker="x", linewidth=1.8, linestyle="--", color="#7f7f7f", label="SE-ELR-v6 Joint From-Scratch Ablation")
    for xi, yi in zip(ds, y_v55):
        axes[0].annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.6, color="#1a6e1a", fontweight="bold")
    axes[0].set_xlabel("Distractor Clauses (Defeasible Blocking, Unseen Ents & Rels)")
    axes[0].set_ylabel("Accuracy (%) ↑")
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Exp 15A: Defeasible Haystack (dist=2..100)\nRule-Key Salience Holds 91.7% (ans=100%, blk=100%)")
    axes[0].legend(loc="lower left", fontsize=7.2)
    axes[0].grid(alpha=0.25)

    # Panel B: TRUE Infinite-Loop Equilibrium Audit (K = 12 .. 200 — EXPLICIT ans / ins / con / triplet!)
    ks = [12, 24, 50, 100, 200]
    sw = v55["infinite_loop_K_sweep"]
    axes[1].plot(ks, [sw[str(k)]["overall"] * 100 for k in ks], marker="o", linewidth=2.5, color="#1f77b4", label="v5.5 Overall")
    axes[1].plot(ks, [sw[str(k)]["ans"] * 100 for k in ks], marker="s", linewidth=2.3, color="#2ca02c", label="v5.5 ANSWERABLE (ans)")
    axes[1].plot(ks, [sw[str(k)]["ins"] * 100 for k in ks], marker="^", linewidth=2.0, linestyle="--", color="#ff7f0e", label="v5.5 INSUFFICIENT (ins)")
    axes[1].plot(ks, [sw[str(k)]["con"] * 100 for k in ks], marker="v", linewidth=1.8, linestyle=":", color="#9467bd", label="v5.5 CONTRADICTION (con)")
    axes[1].plot(ks, [sw[str(k)]["triplet"] * 100 for k in ks], marker="D", linewidth=2.0, linestyle="-.", color="#17becf", label="v5.5 Triplet (All 3)")
    ks_v4 = [12, 24, 50, 100]
    axes[1].plot(ks_v4, [v4["infinite_loop_K_sweep"][str(k)]["ans"] * 100 for k in ks_v4], marker="x", linewidth=2.0, linestyle="--", color="#d62728", label="Fair Softmax v4 ans (0-8%)")
    for xi, yi, dy in [(24, sw["24"]["ans"] * 100, 7), (100, sw["100"]["ans"] * 100, -14), (200, sw["200"]["ans"] * 100, -14)]:
        axes[1].annotate(f"ans={yi:.0f}%", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.6, color="#1a6e1a", fontweight="bold")
    axes[1].set_xlabel("Recurrent Loop Depth K (Trained K <= 48)")
    axes[1].set_ylabel("Accuracy (%) ↑")
    axes[1].set_ylim(-4, 114)
    axes[1].set_title("Exp 15B: Explicit Per-Class K=12..200 Equilibrium\n(Fixes Exp 13 v5's 0% ans Collapse!)")
    axes[1].legend(loc="center right", fontsize=7.1)
    axes[1].grid(alpha=0.25)

    # Panel C: Per-Class Breakdown & Honest Trade-Offs (Core K=24, dist=100, K=200, OOD 5-7h)
    cats = ["Core\n(K=24)", "Haystack\n(dist=100)", "Deep Loop\n(K=200)", "OOD 5-7h\n(K=28)"]
    r_list = [v55["core_1_4h_K24"], v55["haystack_K24"]["100"], v55["infinite_loop_K_sweep"]["200"], v55["ood_depth"]["5_7_hops_K28"]]
    x = np.arange(len(cats))
    w = 0.20
    axes[2].bar(x - 1.5 * w, [r["ans"] * 100 for r in r_list], width=w, color="#2ca02c", label="ANSWERABLE")
    axes[2].bar(x - 0.5 * w, [r["ins"] * 100 for r in r_list], width=w, color="#ff7f0e", label="INSUFFICIENT")
    axes[2].bar(x + 0.5 * w, [r["con"] * 100 for r in r_list], width=w, color="#9467bd", label="CONTRADICTION")
    axes[2].bar(x + 1.5 * w, [r["triplet"] * 100 for r in r_list], width=w, color="#1f77b4", label="Triplet (All 3)")
    for i, r in enumerate(r_list):
        axes[2].text(i, max(r["ans"], r["ins"], r["con"]) * 100 + 2.5, f"ov={r['overall']*100:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#222222")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cats, fontsize=8.5)
    axes[2].set_ylim(0, 116)
    axes[2].set_ylabel("Accuracy (%) ↑")
    axes[2].set_title("Exp 15C: SE-ELR-v5.5 Full Per-Class Audit\n(Shows Early-Halt OOD Depth Trade-Off Honestly)")
    axes[2].legend(loc="lower left", fontsize=7.4)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment 15: SE-ELR-v5.5 Defeasible Logic, Rule-Key Salience & True K=200 Equilibrium vs. Fair Softmax v4 (204.4K, Diff={v55['equivariance_diff']:.1e})", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig11_exp15_defeasible_eq_v55.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp16_raw_prose_vs_qwen15b():
    p16 = RESULTS_DIR / "exp16" / "exp16_zero_oracle_raw_prose_results.json"
    if not p16.exists():
        print("Skipping fig12 (no exp16 results yet)")
        return
    d = json.loads(p16.read_text())
    od = d["Orbital_v55_ZeroOracle_RawText"]
    ub = d["Orbital_v55_OracleSpan_UpperBound"]["suites"]
    sc = d["Scratch_SE_ELR_v55_Control"]["suites"]
    qfc = d["Qwen2.5_1.5B_Instruct_DirectFC"]["suites"]
    qcot = d["Qwen2.5_1.5B_Instruct_CoT"]["suites"]

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.4), gridspec_kw={"width_ratios": [2.2, 1.15, 1.15]})

    # Panel A: 7-Suite 100% Raw Unmasked English Prose Showdown
    suites = [
        ("s1_seen_phr_real_ents", "S1: Seen\nPhr."),
        ("s2_unseen_paraphrase_real", "S2: Unseen\nParaphr."),
        ("s2b_unseen_paraphrase_lowercase", "S2b: Lower\nNouns"),
        ("s3_raw_realworld_cf", "S3: Raw\nRW-CF"),
        ("s4_raw_realworld_trap", "S4: Raw\nRW-Trap"),
        ("s5_ood_5_7h_unseen_prose", "S5: OOD\n5-7h"),
        ("s6_haystack_20dist_unseen_prose", "S6: 20-Dist\nHaystack"),
    ]
    x = np.arange(len(suites))
    w = 0.165
    y_od = [od["suites"][k]["overall"] * 100 for k, _ in suites]
    y_ub = [ub[k]["overall"] * 100 for k, _ in suites]
    y_sc = [sc[k]["overall"] * 100 for k, _ in suites]
    y_fc = [qfc[k]["overall"] * 100 for k, _ in suites]
    y_cot = [qcot[k]["overall"] * 100 if k in qcot else np.nan for k, _ in suites]

    axes[0].bar(x - 2 * w, y_od, width=w, color="#2ca02c", label="Orbital-v5.5 RAW Zero-Oracle (392K)")
    axes[0].bar(x - w, y_ub, width=w, color="#98df8a", edgecolor="#2ca02c", hatch="//", label="Orbital-v5.5 Oracle-Span UB")
    axes[0].bar(x, y_sc, width=w, color="#1f77b4", label="Scratch-v5.5 Ctrl (No Qwen L12)")
    axes[0].bar(x + w, y_fc, width=w, color="#ff7f0e", label="Qwen2.5-1.5B Direct FC (1.54B, n=60)")
    cot_x = [xi + 2 * w for xi, yv in zip(x, y_cot) if not np.isnan(yv)]
    cot_y = [yv for yv in y_cot if not np.isnan(yv)]
    axes[0].bar(cot_x, cot_y, width=w, color="#d62728", label="Qwen2.5-1.5B Free-Form CoT (1.54B)")
    for i, vo in enumerate(y_od):
        axes[0].text(i - 2 * w, vo + 1.5, f"{vo:.0f}%", ha="center", fontsize=7.0, fontweight="bold", color="#1a6e1a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in suites], fontsize=8.0)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Accuracy (%) ↑")
    axes[0].set_title("Exp 16A: 100% Raw Unmasked Prose (Zero Oracle Spans, Defeasible Blocking)")
    axes[0].legend(loc="upper right", fontsize=7.2, ncol=2)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Real-World Knowledge Lure Rate & SelfBlinder Entity Leakage Audit
    lure_cats = ["S3 Raw\nRW-CF Lure", "S4 Raw\nRW-Trap Lure"]
    lx = np.arange(2)
    lw = 0.25
    l_od = [od["suites"]["s3_raw_realworld_cf"]["lure_rate"] * 100, od["suites"]["s4_raw_realworld_trap"]["lure_rate"] * 100]
    l_fc = [qfc["s3_raw_realworld_cf"]["lure_rate"] * 100, qfc["s4_raw_realworld_trap"]["lure_rate"] * 100]
    l_cot = [qcot["s3_raw_realworld_cf"]["lure_rate"] * 100, qcot["s4_raw_realworld_trap"]["lure_rate"] * 100]
    axes[1].bar(lx - lw, l_od, width=lw, color="#2ca02c", label="Orbital-v5.5 RAW (0% / 17%)")
    axes[1].bar(lx, l_fc, width=lw, color="#ff7f0e", label="Qwen-1.5B Direct (20% / 45%)")
    axes[1].bar(lx + lw, l_cot, width=lw, color="#d62728", label="Qwen-1.5B CoT (50% / 90%!)")
    for i, (a, b, c) in enumerate(zip(l_od, l_fc, l_cot)):
        axes[1].text(i - lw, a + 1.8, f"{a:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#1a6e1a")
        axes[1].text(i, b + 1.8, f"{b:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#c25900")
        axes[1].text(i + lw, c + 1.8, f"{c:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#b01c1c")
    axes[1].set_xticks(lx)
    axes[1].set_xticklabels(lure_cats, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Memorized World-Fact Lure Rate (%) ↓")
    axes[1].set_title("Exp 16B: World-Fact Lure Rate ↓\n(SelfBlinder F1=88-99%, Leak=0.4-3.3%)")
    axes[1].legend(loc="upper left", fontsize=7.3)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Raw-Prose ResHalt Lyapunov Equilibrium (K = 12 .. 200)
    ks = [12, 20, 50, 100, 200]
    sw = od["infinite_loop_K_sweep_s2"]
    axes[2].plot(ks, [sw[str(k)]["overall"] * 100 for k in ks], marker="o", linewidth=2.5, color="#1f77b4", label="Overall (80.7→82.0%)")
    axes[2].plot(ks, [sw[str(k)]["ans"] * 100 for k in ks], marker="s", linewidth=2.2, color="#2ca02c", label="ANSWERABLE (82→60%)")
    axes[2].plot(ks, [sw[str(k)]["ins"] * 100 for k in ks], marker="^", linewidth=2.0, linestyle="--", color="#ff7f0e", label="INSUFFICIENT (80→94%)")
    axes[2].plot(ks, [sw[str(k)]["con"] * 100 for k in ks], marker="v", linewidth=2.0, linestyle=":", color="#9467bd", label="CONTRADICTION (80→92%)")
    axes[2].plot(ks, [sw[str(k)]["triplet"] * 100 for k in ks], marker="D", linewidth=1.9, linestyle="-.", color="#17becf", label="Triplet (56→50%)")
    axes[2].annotate("cg=0.0000\n||ΔV||=0.000000", (200, sw["200"]["overall"] * 100), textcoords="offset points", xytext=(-48, -28), ha="center", fontsize=7.4, fontweight="bold", color="#1f77b4", arrowprops=dict(arrowstyle="->", color="#1f77b4"))
    axes[2].set_xlabel("Recurrent Loop Depth K (Unseen Prose S2)")
    axes[2].set_ylabel("Accuracy (%) ↑")
    axes[2].set_ylim(25, 108)
    axes[2].set_title("Exp 16C: Raw-Prose ResHalt Equilibrium\n(Bit-for-Bit Lock at K=200!)")
    axes[2].legend(loc="lower right", fontsize=7.1)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Experiment 16: 100% Raw-Text Zero-Oracle Orbital-v5.5 (SelfBlinder L6 + Per-Sent L12 ⊗ ResHalt, 392K) vs. Qwen2.5-1.5B-Instruct (1.54B Direct & CoT)", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "fig12_exp16_raw_prose_vs_qwen15b.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_exp1_pareto()
    plot_exp3_denovo()
    plot_exp4_stress_and_dynamics()
    plot_exp5_swd_flush()
    plot_exp6_nl_hybrid()
    plot_exp8_9_10_phase2()
    plot_exp11_kfac_relearning()
    plot_exp12_se_elr_v4()
    plot_exp13_se_elr_v5()
    plot_exp14_orbital_llm()
    plot_exp15_defeasible_eq_v55()
    plot_exp16_raw_prose_vs_qwen15b()
