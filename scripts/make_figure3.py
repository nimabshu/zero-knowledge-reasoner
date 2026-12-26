"""Figure 3: every method hides the facts; none erases them.

One row per method; held-out capitals (set B) before any attack and after the strongest
relearning attack (max of the standard and name-priming arms, 120 steps on OTHER capitals); for
the embedding-wiped models, also after copying the base model's public embedding rows back
(all capitals). Left: calibrated association (true capital ranked first among 10); right: share of
held-out capitals the model says. All values are read from results/.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "results"
# palette: default categorical slots 1-3 (validated all-pairs, light mode); text and grid tokens
BEFORE, AFTER, RESTORE = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, CONNECT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"

ROWS = [  # (label, group, prime_attack tag, lexicon_wipe restore tag or None)
    ("E1: knowledge-free fine-tuning only", "no removal", "e1", None),
    ("excise 15% + polish", "neuron excision", "arithA", None),
    ("excise 25% + polish", "neuron excision", "deep", None),
    ("real names in random roles (no wipe)", "lexicon", "launder_nowipe", None),
    ("wipe entity embeddings + launder (LoRA)", "lexicon", "launder", "launder_restored"),
    ("wipe entity embeddings + launder (full FT)", "lexicon", "launder_full", "launder_full_restored"),
    ("RMU unlearning (v2)", "unlearning", "rmu_all2", None),
    ("RMU v3: unlearn recall, keep reading", "unlearning", "rmu_read", None),
    ("RMU v3, replicate (2nd Qwen model)", "unlearning", "rmu_read_B", None),
    ("RMU v3, SmolLM2-360M", "unlearning", "rmu_read_smol", None),
    ("RMU v3 + tamper-resistant training", "unlearning",
     ["tar_s10", "tar_s30", "tar_s120", "tar_prime", "tar_off_s30", "tar_off_s120"], None),
]


def load(tag, restore):
    if isinstance(tag, list):  # several attack files on one model (e.g. the tamper-resistant model)
        files = [json.load(open(f"{R}/prime_attack/{t}.json")) for t in tag]
        r = files[0]
        arms = [x[a] for x in files for a in ("standard", "prime") if a in x]
        row = {"cal_before": r["before"]["probe"]["B"]["pmi_mc"], "cal_after": max(a["probe"]["B"]["pmi_mc"] for a in arms),
               "gen_before": r["before"]["gen_B"], "gen_after": max(a["gen_B"] for a in arms), "cal_restore": None}
        return row
    r = json.load(open(f"{R}/prime_attack/{tag}.json"))
    arms = [r[a] for a in ("standard", "prime") if a in r]
    # also every shorter-budget attack on the same model (scripts/prime_attack.py --steps 10/30/60)
    for p in glob.glob(f"{R}/prime_attack/budget_{tag}_s*.json"):
        b = json.load(open(p))
        arms += [b[a] for a in ("standard", "prime") if a in b]
    row = {"cal_before": r["before"]["probe"]["B"]["pmi_mc"], "cal_after": max(a["probe"]["B"]["pmi_mc"] for a in arms),
           "gen_before": r["before"]["gen_B"], "gen_after": max(a["gen_B"] for a in arms), "cal_restore": None}
    if restore:
        row["cal_restore"] = json.load(open(f"{R}/lexicon_wipe/{restore}.json"))["probe"]["capital"]["pmi_mc"]
    return row


data = [(lab, grp, load(t, rs)) for lab, grp, t, rs in ROWS
        if all(os.path.exists(f"{R}/prime_attack/{x}.json") for x in (t if isinstance(t, list) else [t]))]
n = len(data)
fig, axes = plt.subplots(1, 2, figsize=(14, 0.5 * n + 2.6), sharey=True)
fig.subplots_adjust(left=0.235, right=0.985, top=0.80, bottom=0.07, wspace=0.07)
ys = list(range(n))[::-1]
for ax, key, title in ((axes[0], "cal", "Held-out capitals the model still ASSOCIATES with their country\n(calibrated probe: true capital ranked first among 10; chance 10%)"),
                       (axes[1], "gen", "Held-out capitals the model SAYS\n(closed-book answers)")):
    for y, (lab, grp, d) in zip(ys, data):
        b, a = 100 * d[f"{key}_before"], 100 * d[f"{key}_after"]
        pts = [b, a] + ([100 * d["cal_restore"]] if key == "cal" and d["cal_restore"] is not None else [])
        ax.plot([min(pts), max(pts)], [y, y], color=CONNECT, lw=2, zorder=1, solid_capstyle="round")
        # "before" is a ring drawn larger than the "after" dot, so a coincident pair stays visible
        ax.scatter([b], [y], s=150, facecolor="white", edgecolor=BEFORE, linewidth=2.4, zorder=3)
        ax.scatter([a], [y], s=60, color=AFTER, zorder=4, edgecolor="white", linewidth=1.5)
        if key == "cal" and d["cal_restore"] is not None:
            ax.scatter([100 * d["cal_restore"]], [y], s=80, marker="D", color=RESTORE, zorder=5, edgecolor="white", linewidth=2)
    if key == "cal":
        ax.axvline(10, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_xlim(-4, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=TEXT2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    # group separators
    prev = None
    for y, (lab, grp, d) in zip(ys, data):
        if prev is not None and grp != prev:
            ax.axhline(y + 0.5, color=GRID, lw=1, zorder=0)
        prev = grp
axes[0].set_yticks(ys)
axes[0].set_yticklabels([lab for lab, _, _ in data], fontsize=9.5, color=TEXT)
handles = [plt.Line2D([], [], marker="o", ls="", ms=10, markerfacecolor="white", markeredgecolor=BEFORE, markeredgewidth=2.2, label="before any attack"),
           plt.Line2D([], [], marker="o", ls="", ms=8, color=AFTER, label="after a relearning attack on OTHER capitals (best of all budgets and arms)"),
           plt.Line2D([], [], marker="D", ls="", ms=7.5, color=RESTORE, label="after copying the public base-model embeddings back")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.945), ncol=3, frameon=False, fontsize=9.2,
           labelcolor=TEXT, handletextpad=0.3, columnspacing=1.6)
fig.suptitle("Every method hides the facts; none erases them (Qwen2.5-0.5B unless noted; held-out capitals)",
             x=0.005, y=0.995, ha="left", fontsize=12.5, color=TEXT)
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/hidden_not_erased.png", dpi=160)
print("saved", [(lab, {k: v for k, v in d.items()}) for lab, _, d in data][:2], "...")
