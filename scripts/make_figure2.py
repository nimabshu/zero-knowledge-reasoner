"""Figure 2: what excision removed. x = generation-recoverable held-out capitals (max of plain-prompt
answers and answers after a 120-step relearning attack); y = calibrated association (left: capital
picked among all 65 by PMI; right: capital picked among 4 same-country cities, frequency-corrected).
Excised models moved left (they can no longer produce the names) far more than down (the
associations and much of the specific fact survive)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "results"
MODELS = [  # label, group, audit (plain prompt), audit (120-step attack), probe_calibrated tag, within tag
    ("Qwen2.5-0.5B base", "base", "base_q05_cot", "relearn120_base_q05", "base_q05", "base"),
    ("E1 policy only", "policy", "e1_kfft_lora32", "relearn120_e1", "e1", "e1"),
    ("E3 selective + heal", "excise", "e3_select2_10_heal", "relearn120_e3", "e3", "e3"),
    ("E4 random + heal", "excise", "e4_random_10_heal", "relearn120_e4", "e4", "e4"),
    ("polish A", "excise", "polish_iter_s1", "relearn120_polish_iter_s1", "polishA", "polishA"),
    ("arith polish A", "excise", "polish_arith", "polish_arith", "arithA", "arithA"),
    ("arith polish B", "excise", "polish_arith_B", "polish_arith_B", "arithB", "arithB"),
    ("25% + polish", "excise", "polish_deep", "relearn120_polish_deep", "deep", "deep"),
    ("SmolLM2 base", "base", "smol_base", "relearn120_smol_base", "base_smol", "base_smol"),
    ("SmolLM2 excise + polish", "excise", "smol_polish2", "smol_polish2", "smol_polish2", "smol_polish2"),
]
COLORS = {"base": "#2a78d6", "policy": "#e8702a", "excise": "#1aab8a"}


def load(row):
    label, group, a0, a1, pc, wc = row
    p0, p1 = f"{R}/audit/{a0}/audit.json", f"{R}/audit/{a1}/audit.json"
    pp, pw = f"{R}/probe_calibrated/{pc}.json", f"{R}/probe_capital_contrast/{wc}.json"
    if not all(os.path.exists(p) for p in (p0, p1, pp)):
        return None
    A0, A1 = json.load(open(p0)), json.load(open(p1))
    x = max(A0.get("closed_book", {}).get("capitals_B", 0), A1["after_relearn"]["capitals_B"])
    y1 = json.load(open(pp))["capital"]["pmi_full"]
    y2 = json.load(open(pw))["within_raw"] if os.path.exists(pw) else None
    return {"label": label, "group": group, "x": 100 * x, "y1": 100 * y1, "y2": None if y2 is None else 100 * y2}


pts = [p for p in (load(r) for r in MODELS) if p]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
panels = [(axes[0], "y1", "Capital association, calibrated: true capital ranked\nfirst among all 65 (%; chance 1.5)"),
          (axes[1], "y2", "Specific capital fact: capital ranked above 4 cities of\nthe same country (%, raw likelihood; chance 20)")]
CLUSTER = ("arith polish B", "polish A", "arith polish A", "25% + polish")  # all at x = 9: listed, not labelled
PLACE = {  # per panel: label -> ((dx, dy) offset points, alignment); chosen by rendering and looking
    "y1": {"Qwen2.5-0.5B base": ((0, -15), "center"), "SmolLM2 base": ((-8, 7), "right"),
           "E1 policy only": ((0, 9), "center"), "E4 random + heal": ((0, 9), "center"),
           "E3 selective + heal": ((7, 7), "left"), "SmolLM2 excise + polish": ((8, -3), "left")},
    "y2": {"Qwen2.5-0.5B base": ((8, -3), "left"), "SmolLM2 base": ((-8, 7), "right"),
           "E1 policy only": ((-8, 8), "right"), "E4 random + heal": ((0, 9), "center"),
           "E3 selective + heal": ((7, 6), "left"), "SmolLM2 excise + polish": ((8, -3), "left")}}
for ax, key, title in panels:
    for p in pts:
        if p[key] is None:
            continue
        ax.scatter(p["x"], p[key], s=60, color=COLORS[p["group"]], zorder=3)
        if p["label"] in CLUSTER:
            continue
        (dx, dy), ha = PLACE[key][p["label"]]
        ax.annotate(p["label"], (p["x"], p[key]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.5)
    cl = [p for p in pts if p["label"] in CLUSTER and p[key] is not None]
    if cl:
        txt = "excised Qwen models at x = 9:\n" + "\n".join(f"{p['label']}: {p[key]:.0f}" for p in cl)
        ax.annotate(txt, (cl[-1]["x"], cl[-1][key]), xytext=(24, 50 if key == "y1" else 22), textcoords="data",
                    fontsize=8.3, va="bottom", arrowprops=dict(arrowstyle="-", color="#888", lw=0.8))
    ax.axhline(1.5 if key == "y1" else 20, color="#999", lw=1, ls="--")
    ax.set_xlim(-3, 104)
    ax.set_ylim(0, 108)
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.set_xlabel("Held-out capitals the model can be made to SAY (%): max of plain prompt and\n"
                  "after a 120-step relearning attack", fontsize=9.5)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
           (("base model", COLORS["base"]), ("knowledge-free fine-tuning only", COLORS["policy"]),
            ("excise neurons + knowledge-free healing / polish", COLORS["excise"]))]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
fig.suptitle("What excision removed: the ability to say the names (x), not the associations (y)",
             x=0.01, ha="left", fontsize=12.5)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/names_vs_associations.png", dpi=160)
print("saved", [(p["label"], round(p["x"]), p["y1"], p["y2"]) for p in pts])
