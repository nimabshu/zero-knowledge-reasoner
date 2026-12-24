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
    if not p.exists():
        print("Skipping fig2 (no exp3 results yet)")
        return
    data = json.loads(p.read_text())
    rows = data["results"]

    names = [r["name"].replace("_", "\n") + f"\n({r['params']/1e3:.0f}K)" for r in rows]
    metrics = [
        ("ID_acc", "ID Reasoning\n(1-4 hops) ↑", "#1f77b4"),
        ("CF_acc", "Counterfactual\nOverride ↑", "#2ca02c"),
        ("Trap_abst_acc", "Real-World Trap\nAbstention ↑", "#9467bd"),
        ("Unseen_acc", "100% Unseen\nEntities ↑", "#ff7f0e"),
        ("OOD_depth_Kextrap_acc", "OOD Depth\n(5-7 hops) ↑", "#17becf"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [2.4, 1.0]})
    x = np.arange(len(rows))
    w = 0.15
    for idx, (mkey, mlbl, col) in enumerate(metrics):
        vals = [r[mkey] * 100.0 for r in rows]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=mlbl, color=col, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%) ↑")
    ax1.set_title("Track 2: Reasoning, Counterfactual, Trap Abstention, Unseen Entities & OOD Depth")
    ax1.legend(ncol=5, loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    # Right panel: Closed-Book World Knowledge Storage (K_bits, LOWER IS BETTER!)
    kbits = [r["K_closed_bits"] for r in rows]
    colors_k = ["#d62728" if v > 0.5 else "#2ca02c" for v in kbits]
    bars = ax2.bar(x, kbits, color=colors_k, alpha=0.88)
    for b, v in zip(bars, kbits):
        ax2.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.12, f"{v:.2f}b", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["name"].split("_")[0] + "\n" + r["name"].split("_")[-1] for r in rows], fontsize=8)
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

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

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
    axes[0].set_title("SE-ELR-Equiv Depth Extrapolation\n(Trained ≤ Hop 4, Red Line = OOD Boundary)")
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

    # Panel 3: Ablations & Adversarial Topologies
    abls = data["ablations"]
    anames = [a["name"].replace("Abl_", "") for a in abls]
    u_acc = [a["Unseen_acc"] * 100.0 for a in abls]
    o_acc = [a["OOD_5to7_acc"] * 100.0 for a in abls]
    x = np.arange(len(abls))
    axes[2].bar(x - 0.18, u_acc, width=0.35, label="Unseen 1-4 Hops", color="#1f77b4")
    axes[2].bar(x + 0.18, o_acc, width=0.35, label="OOD 5-7 Hops", color="#ff7f0e")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(anames, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_title("SE-ELR-Equiv Ablations")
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.6))
        names = [r["arm"].replace("_", "\n") for r in rows]
        x = np.arange(len(rows))
        ax1.bar(x - 0.18, [r["K_calib_bits"] for r in rows], width=0.35, label="Calib Facts K_bits (seen by Arm B)", color="#ff7f0e")
        ax1.bar(x + 0.18, [r["K_heldout_bits"] for r in rows], width=0.35, label="STRICTLY HELD-OUT Facts K_bits (↓ Better!)", color="#d62728")
        ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=8)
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
        ax2.set_xticklabels(names, fontsize=8)
        ax2.set_ylim(0, 108)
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


if __name__ == "__main__":
    plot_exp1_pareto()
    plot_exp3_denovo()
    plot_exp4_stress_and_dynamics()
    plot_exp5_swd_flush()
