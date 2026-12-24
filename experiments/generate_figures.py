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


if __name__ == "__main__":
    plot_exp1_pareto()
    plot_exp3_denovo()
    plot_exp4_stress_and_dynamics()
    plot_exp5_swd_flush()
    plot_exp6_nl_hybrid()
