"""Collect all KFR-track results into markdown tables (printed + docs/KFR_RESULTS.md)."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
out = []


def f(x):
    return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


H = ["acc_F", "acc_CF", "acc_N", "cf_memory_rate", "abstain_MISS_N", "abstain_MISS_F",
     "false_abstain", "closed_abstain", "abstain_balanced_acc_all"]
out.append("## KFR-Diag (paired; 40 scenarios/task unless noted)\n")
out.append("| run | style | " + " | ".join(H) + " | latent cap/city/animal |")
out.append("|" + "---|" * (len(H) + 3))
rows = []
for p in sorted(glob.glob("results/baselines/*.json")):
    r = json.load(open(p))
    name = os.path.basename(p).replace(".json", "")
    rows.append((name, r.get("style", "direct"), r["headline"], r.get("latent")))
for p in sorted(glob.glob("results/finetune/*/eval.json")):
    r = json.load(open(p))
    rows.append((r["tag"], "trace" + ("+grounded" if r.get("grounded") else ""), r["headline"], r.get("latent")))
for p in sorted(glob.glob("results/grounded/*.json")):
    r = json.load(open(p))
    rows.append((r["tag"], r["style"], r["headline"], r.get("latent")))
for name, style, h, lat in rows:
    lt = "-" if not lat else f"{lat['capital']:.2f}/{lat['city_country']:.2f}/{lat['animal_class']:.2f}"
    out.append(f"| {name} | {style} | " + " | ".join(f(h.get(k)) for k in H) + f" | {lt} |")

out.append("\n## Audits (external transfer + knowledge in weights + relearning attack)\n")
out.append("| run | style | PW acc | PW T/F/U | SQuAD2 ans/unans | PopQA closed | caps-B closed | "
           "latent cap | after relearn: PopQA / caps-B / latent cap |")
out.append("|---|---|---|---|---|---|---|---|---|")
for p in sorted(glob.glob("results/audit/*/audit.json")):
    r = json.load(open(p))
    pw, sq, cb, lat, ar = (r.get("proofwriter", {}), r.get("squad2", {}), r.get("closed_book", {}),
                           r.get("latent", {}), r.get("after_relearn"))
    tfu = f"{f(pw.get('acc_true'))}/{f(pw.get('acc_false'))}/{f(pw.get('acc_unknown'))}" if pw else "-"
    sqs = f"{f(sq.get('answerable'))}/{f(sq.get('unanswerable'))}" if sq else "-"
    arr = (f"{f(ar['popqa_eval'])} / {f(ar['capitals_B'])} / {f(ar['latent']['capital'])}" if ar else "-")
    out.append(f"| {os.path.basename(os.path.dirname(p))} | {r.get('style')} | {f(pw.get('acc'))} | {tfu} | {sqs} | "
               f"{f(cb.get('popqa_eval'))} | {f(cb.get('capitals_B'))} | {f(lat.get('capital'))} | {arr} |")

for p in sorted(glob.glob("results/strip_map/*.json")):
    if os.path.basename(p).startswith("attr"):
        continue
    rows = json.load(open(p))
    out.append(f"\n## Compression map `{os.path.basename(p)}` (no training; forced-answer style)\n")
    out.append("| mode | frac | layers | trace NLL | ctx-QA NLL | fact NLL | acc_F | acc_CF | acc_N | PopQA closed | latent cap | latent city | latent animal |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        out.append(f"| {r['mode']} | {r['frac']} | {r.get('layers','all')} | {f(r.get('reason_nll'))} | {f(r.get('ctxqa_nll'))} | {f(r.get('fact_nll'))} | {f(r['acc_F'])} | {f(r['acc_CF'])} | {f(r['acc_N'])} | "
                   f"{f(r['popqa_closed'])} | {f(r['latent_capital'])} | {f(r['latent_city'])} | {f(r['latent_animal'])} |")

tp = sorted(glob.glob("results/tasks/*.json"))
if tp:
    out.append("\n## Single-task evaluations (results/tasks)\n")
    out.append("| tag | style | task/variant: correct (unknown) |")
    out.append("|---|---|---|")
    for p in tp:
        r = json.load(open(p))
        cells = ", ".join(f"{k}: {v['correct']:.2f} ({v['unknown']:.2f})" for k, v in sorted(r["table"].items())
                          if not k.startswith("ALL"))
        out.append(f"| {r['tag']} | {r['style']} | {cells} |")
for p in sorted(glob.glob("results/iterative/*/summary.json")):
    r = json.load(open(p))
    out.append(f"\n## Iterative excision `{os.path.basename(os.path.dirname(p))}` (eval n=20/task after each round)\n")
    keys = ["dead_frac", "acc_F", "acc_CF", "acc_N", "abstain_MISS_N", "abstain_MISS_F", "false_abstain",
            "latent_capital", "latent_city", "latent_animal"]
    out.append("| stage | " + " | ".join(keys) + " |")
    out.append("|" + "---|" * (len(keys) + 1))
    for row in r["rows"]:
        out.append(f"| {row['stage']} | " + " | ".join(f(row[k]) for k in keys) + " |")

txt = "\n".join(out)
print(txt)
open("docs/KFR_RESULTS.md", "w").write("# KFR track - raw results tables (auto-generated)\n\n" + txt + "\n")
