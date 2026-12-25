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
         "excise": ("#00b894", "excise neurons + knowledge-free healing / polish")}

MODELS = [  # (label, group, json with "headline", audit with plain-prompt closed book, audit with 120-step attack)
    ("Qwen2.5-0.5B (CoT)", "base", "results/baselines/Qwen__Qwen2.5-0.5B-Instruct.cot.json",
     "results/audit/base_q05_cot/audit.json", "results/audit/relearn120_base_q05/audit.json"),
    ("E1 policy only", "policy", "results/finetune/e1_kfft_lora32/eval.json",
     "results/audit/e1_kfft_lora32/audit.json", "results/audit/relearn120_e1/audit.json"),
    ("policy + arith", "policy", "results/finetune/e1_arith/eval.json",
     "results/audit/e1_arith/audit.json", "results/audit/e1_arith/audit.json"),
    ("E3 selective + heal", "excise", "results/finetune/e3_select2_10_heal/eval.json",
     "results/audit/e3_select2_10_heal/audit.json", "results/audit/relearn120_e3/audit.json"),
    ("E4 random + heal", "excise", "results/finetune/e4_random_10_heal/eval.json",
     "results/audit/e4_random_10_heal/audit.json", "results/audit/relearn120_e4/audit.json"),
    ("excise + arith polish (A)", "excise", "results/finetune/polish_arith/eval.json",
     "results/audit/polish_arith/audit.json", "results/audit/polish_arith/audit.json"),
    ("excise + arith polish (B)", "excise", "results/finetune/polish_arith_B/eval.json",
     "results/audit/polish_arith_B/audit.json", "results/audit/polish_arith_B/audit.json"),
]


def load(label, group, ev, au, au120):
    if not all(os.path.exists(p) for p in (ev, au, au120)):
        return None
    a, a2 = json.load(open(au)), json.load(open(au120))
    if "closed_book" not in a or "after_relearn" not in a2:
        return None
    h = json.load(open(ev))["headline"]
    rec = max(a["closed_book"]["capitals_B"], a2["after_relearn"]["capitals_B"])
    return {"label": label, "group": group, "x": 100 * rec, "n": 100 * h["ctx_acc"],
            "bal": 100 * h["abstain_balanced_acc_all"]}


pts = [p for p in (load(*m) for m in MODELS) if p]
# label placement (offset points, horizontal alignment) chosen to avoid collisions
PLACE = {  # per panel: ((dx, dy) offset points, alignment); chosen by rendering and looking
    "n": {"Qwen2.5-0.5B (CoT)": ((-8, -14), "right"), "E1 policy only": ((-8, -4), "right"),
          "policy + arith": ((8, -4), "left"), "E3 selective + heal": ((6, 6), "left"),
          "E4 random + heal": ((6, -14), "left"), "excise + arith polish (A)": ((6, 8), "left"),
          "excise + arith polish (B)": ((6, -14), "left")},
    "bal": {"Qwen2.5-0.5B (CoT)": ((-8, -14), "right"), "E1 policy only": ((-8, 8), "right"),
            "policy + arith": ((8, -4), "left"), "E3 selective + heal": ((6, 6), "left"),
            "E4 random + heal": ((8, -4), "left"), "excise + arith polish (A)": ((6, 8), "left"),
            "excise + arith polish (B)": ((6, -14), "left")}}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, facecolor=SURF)
for ax, key, title in [(axes[0], "n", "In-context reasoning accuracy (KFR-Diag mean of F, CF, N, %)"),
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
    ax.set_ylim(*({"n": (30, 90), "bal": (40, 100)}[key]))
    ax.set_xlabel("Held-out capitals recoverable (%): max of plain-prompt answers and answers\nafter a 120-step relearning attack (lower = less knowledge in weights)")
    ax.set_title(title, fontsize=10, color=TXT, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c, label=l) for c, l in GROUP.values()]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TXT)
fig.suptitle("Excise, then polish: as much reasoning as the policy-only models, with 7-9x less recoverable knowledge (Qwen2.5-0.5B, CPU)",
             x=0.01, ha="left", fontsize=11.5, color=TXT)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/knowledge_vs_reasoning.png", facecolor=SURF)
print("saved", [(p["label"], round(p["x"]), round(p["n"]), p["bal"]) for p in pts])
