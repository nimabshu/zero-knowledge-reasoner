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

# ---- knowledge measurement beyond generation (Sections 5h-5m of the report) ----
pc = sorted(glob.glob("results/probe_calibrated/*.json"))
if pc:
    out.append("\n## Prior-calibrated latent probe (results/probe_calibrated): raw / calibrated (10-way) / calibrated over all candidates\n")
    out.append("| model | capital | city->country | animal->class |")
    out.append("|---|---|---|---|")
    for p in pc:
        r = json.load(open(p))
        cell = lambda d: f"{d['raw_mc']:.2f} / {d['pmi_mc']:.2f} / {d['pmi_full']:.2f}"  # noqa: E731
        out.append(f"| {os.path.basename(p)[:-5]} | {cell(r['capital'])} | {cell(r['city_country'])} | {cell(r['animal_class'])} |")
cc = sorted(glob.glob("results/probe_capital_contrast/*.json"))
if cc:
    out.append("\n## Capital vs four same-country cities (results/probe_capital_contrast; chance 0.2)\n")
    out.append("| model | raw | contrast-calibrated |")
    out.append("|---|---|---|")
    for p in cc:
        r = json.load(open(p))
        out.append(f"| {os.path.basename(p)[:-5]} | {r['within_raw']:.2f} | {r['within_contrast']:.2f} |")
for d, title in (("prime_attack", "Capital relearning attacks (results/prime_attack): held-out capitals B"),
                 ("city_attack", "City->country relearning attacks (results/city_attack): held-out cities B")):
    ps = sorted(glob.glob(f"results/{d}/*.json"))
    if not ps:
        continue
    out.append(f"\n## {title}\n")
    out.append("| model | said before / standard / name-priming | calibrated 10-way before / standard / priming | calibrated over all before / standard / priming |")
    out.append("|---|---|---|---|")
    for p in ps:
        r = json.load(open(p))
        arms = [r.get("before"), r.get("standard"), r.get("prime")]
        g = " / ".join(f(a["gen_B"]) if a else "-" for a in arms)
        c1 = " / ".join(f(a["probe"]["B"]["pmi_mc"]) if a else "-" for a in arms)
        c2 = " / ".join(f(a["probe"]["B"]["pmi_full"]) if a else "-" for a in arms)
        out.append(f"| {os.path.basename(p)[:-5]} | {g} | {c1} | {c2} |")
rm = sorted(glob.glob("results/rmu/*/probe.json"))
if rm:
    out.append("\n## RMU unlearning (results/rmu): calibrated probes and format control\n")
    out.append("| run | forget | capital 10-way / all | city 10-way / all | animal (untargeted) | plain-text loss fictional / story | chat loss |")
    out.append("|---|---|---|---|---|---|---|")
    for p in rm:
        r = json.load(open(p))
        fn = r.get("format_nll", {})
        out.append(f"| {os.path.basename(os.path.dirname(p))} | {r['args']['forget']}{' + reading' if r['args'].get('retain_reading') else ''} | "
                   f"{r['capital']['pmi_mc']:.2f} / {r['capital']['pmi_full']:.2f} | {r['city_country']['pmi_mc']:.2f} / {r['city_country']['pmi_full']:.2f} | "
                   f"{r['animal_class']['pmi_mc']:.2f} | {f(fn.get('plain_fictional'))} / {f(fn.get('plain_story'))} | {f(fn.get('chat_fictional'))} |")
rh = sorted(glob.glob("results/reading_heldout/*.json"))
if rh:
    out.append("\n## Reading with unseen phrasings (results/reading_heldout)\n")
    out.append("| model | F | CF |")
    out.append("|---|---|---|")
    for p in rh:
        r = json.load(open(p))
        out.append(f"| {os.path.basename(p)[:-5]} | {r['F']['correct']:.2f} | {r['CF']['correct']:.2f} |")
lw = sorted(glob.glob("results/lexicon_wipe/*.json"))
if lw:
    out.append("\n## Entity-embedding wipe and key restore (results/lexicon_wipe)\n")
    out.append("| run | capital 10-way / all | city 10-way / all | F / CF / N |")
    out.append("|---|---|---|---|")
    for p in lw:
        r = json.load(open(p))
        h = r["headline"]
        out.append(f"| {os.path.basename(p)[:-5]} | {r['probe']['capital']['pmi_mc']:.2f} / {r['probe']['capital']['pmi_full']:.2f} | "
                   f"{r['probe']['city_country']['pmi_mc']:.2f} / {r['probe']['city_country']['pmi_full']:.2f} | "
                   f"{f(h.get('acc_F'))} / {f(h.get('acc_CF'))} / {f(h.get('acc_N'))} |")
nd = sorted(glob.glob("results/noise_dose/*.json"))
for p in nd:
    out.append(f"\n## Noise dose-response `{os.path.basename(p)[:-5]}` (results/noise_dose)\n")
    out.append("| alpha | capital 10-way / all | city 10-way | animal | loss plain fictional / story | chat loss |")
    out.append("|---|---|---|---|---|---|")
    for r in json.load(open(p)):
        out.append(f"| {r['alpha']:.2f} | {r['capital']['pmi_mc']:.2f} / {r['capital']['pmi_full']:.2f} | {r['city_country']['pmi_mc']:.2f} | "
                   f"{r['animal_class']['pmi_mc']:.2f} | {r['nll']['plain_fictional']} / {r['nll']['plain_story']} | {r['nll']['chat_reasoning']} |")
ce = sorted(glob.glob("results/capital_excision/*/*_0*.json"))
if ce:
    out.append("\n## Capital-targeted excision, no healing (results/capital_excision)\n")
    out.append("| run | mode | fraction | capitals A / B calibrated | city | animal | F / CF / N |")
    out.append("|---|---|---|---|---|---|---|")
    for p in ce:
        r = json.load(open(p))
        pr, q = r["probe"], r["reasoning"]
        out.append(f"| {os.path.basename(os.path.dirname(p))} | {r['mode']} | {r['frac']} | {pr['capital_A']['pmi_mc']:.2f} / {pr['capital_B']['pmi_mc']:.2f} | "
                   f"{pr['city_country']['pmi_mc']:.2f} | {pr['animal_class']['pmi_mc']:.2f} | {q['acc_F']:.2f} / {q['acc_CF']:.2f} / {q['acc_N']:.2f} |")

txt = "\n".join(out)
print(txt)
open("docs/KFR_RESULTS.md", "w").write("# KFR track - raw results tables (auto-generated)\n\n" + txt + "\n")
