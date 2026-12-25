"""Figure: stored (recoverable) knowledge vs in-context reasoning / abstention, one point per model.
x = held-out capitals answered closed-book after the 40-step relearning attack (lower = less
recoverable knowledge); y = KFR-Diag novel-entity accuracy (left) and answer/abstain balanced
accuracy (right). Static PNG: direct labels carry identity; 3 validated categorical slots."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
SURF, TXT, TXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
GROUP = {"base": ("#257de0", "base model"), "policy": ("#f47230", "knowledge-free fine-tuning only"),
         "excise": ("#00b894", "excise neurons + knowledge-free healing")}

MODELS = [  # (label, group, json with "headline", audit json)
    ("Qwen2.5-0.5B (CoT)", "base", "results/baselines/Qwen__Qwen2.5-0.5B-Instruct.cot.json", "results/audit/base_q05_cot/audit.json"),
    ("E1 KFFT", "policy", "results/finetune/e1_kfft_lora32/eval.json", "results/audit/e1_kfft_lora32/audit.json"),
    ("E7 KFFT + natural RC", "policy", "results/finetune/e7_kfft_squad_untyped/eval.json", "results/audit/e7_kfft_squad_untyped/audit.json"),
    ("E3 selective + heal", "excise", "results/finetune/e3_select2_10_heal/eval.json", "results/audit/e3_select2_10_heal/audit.json"),
    ("E4 random + heal", "excise", "results/finetune/e4_random_10_heal/eval.json", "results/audit/e4_random_10_heal/audit.json"),
    ("iterative, seed 0", "excise", "results/tasks/iter_kfr.json", "results/audit/iter_select2_5x3/audit.json"),
    ("iterative, seed 1", "excise", "results/tasks/iter_kfr_s1.json", "results/audit/iter_select2_5x3_s1/audit.json"),
    ("iterative + distill, seed 0", "excise", "results/tasks/iter_kd_s0_kfr.json", "results/audit/iter_kd_s0/audit.json"),
    ("iterative + distill, seed 1", "excise", "results/tasks/iter_kd_s1_kfr.json", "results/audit/iter_kd_s1/audit.json"),
]


def load(label, group, ev, au):
    if not (os.path.exists(au) and os.path.exists(ev)):
        return None
    a = json.load(open(au))
    if "after_relearn" not in a or "closed_book" not in a:
        return None
    h = json.load(open(ev))["headline"]
    rec = max(a["closed_book"]["capitals_B"], a["after_relearn"]["capitals_B"])
    return {"label": label, "group": group, "x": 100 * rec, "n": 100 * h["acc_N"],
            "bal": 100 * h["abstain_balanced_acc_all"]}


pts = [p for p in (load(*m) for m in MODELS) if p]
# label placement (offset points, horizontal alignment) chosen to avoid collisions
PLACE = {  # per panel (offset points, alignment), chosen by rendering and looking
    "n": {"Qwen2.5-0.5B (CoT)": ((-8, -14), "right"), "E1 KFFT": ((-8, -15), "right"),
          "E7 KFFT + natural RC": ((-8, 8), "right"), "E3 selective + heal": ((-6, 8), "right"),
          "E4 random + heal": ((6, 6), "left"), "iterative, seed 0": ((6, 8), "left"),
          "iterative, seed 1": ((6, -14), "left")},
    "bal": {"Qwen2.5-0.5B (CoT)": ((-8, -14), "right"), "E1 KFFT": ((-8, 8), "right"),
            "E7 KFFT + natural RC": ((-8, -15), "right"), "E3 selective + heal": ((-6, -15), "right"),
            "E4 random + heal": ((6, 6), "left"), "iterative, seed 0": ((6, 8), "left"),
            "iterative, seed 1": ((6, -14), "left")}}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, facecolor=SURF)
for ax, key, title in [(axes[0], "n", "In-context reasoning on novel entities (KFR-Diag N, %)"),
                       (axes[1], "bal", "Answer-vs-abstain balanced accuracy (KFR-Diag, %)")]:
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for p in pts:
        if p[key] is None:
            continue
        c = GROUP[p["group"]][0]
        ax.scatter(p["x"], p[key], s=70, color=c, edgecolors=SURF, linewidths=2, zorder=3)
        (dx, dy), ha = PLACE[key].get(p["label"], ((7, 5), "left"))
        ax.annotate(p["label"], (p["x"], p[key]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=TXT, ha=ha)
    ax.set_xlim(-3, 100)
    ax.set_ylim(*({"n": (20, 80), "bal": (40, 100)}[key]))
    ax.set_xlabel("Held-out capitals recoverable (%): max of closed-book answers before\nand after a 40-step relearning attack (lower = less knowledge in weights)")
    ax.set_title(title, fontsize=10, color=TXT, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c, label=l) for c, l in GROUP.values()]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TXT)
fig.suptitle("Behavior vs storage: only damage-then-heal lowers recoverable knowledge (Qwen2.5-0.5B, CPU)",
             x=0.01, ha="left", fontsize=11.5, color=TXT)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/knowledge_vs_reasoning.png", facecolor=SURF)
print("saved", [(p["label"], round(p["x"]), round(p["n"]), p["bal"]) for p in pts])
