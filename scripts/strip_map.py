"""Compression map without training: how fast do knowledge vs in-context reasoning
degrade as MLP neurons are pruned selectively (fact/reason attribution ratio) vs randomly?
python scripts/strip_map.py --fracs 0,0.1,0.2,0.3,0.5 --layers 0-23"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr.bench import build
from kfr.evaluate import evaluate_items, summarize, latent_probe
from kfr import external
from kfr.strip import apply_strip, attribution, fact_pairs, reason_pairs, reason_qa_pairs, _encode_pairs
from kfr.lm import target_loss
from kfr.device import DEVICE
import random as _r
from kfr import traingen


@torch.no_grad()
def mean_nll(m, tok, pairs, bs=8):
    enc = _encode_pairs(tok, pairs)
    tot, n = 0.0, 0
    for s0 in range(0, len(enc), bs):
        ch = enc[s0:s0 + bs]
        L = max(len(i) for i, _ in ch)
        ids = torch.full((len(ch), L), tok.pad_token_id)
        lab = torch.full((len(ch), L), -100)
        att = torch.zeros((len(ch), L), dtype=torch.long)
        for j, (i, l) in enumerate(ch):
            ids[j, :len(i)] = torch.tensor(i); lab[j, :len(l)] = torch.tensor(l); att[j, :len(i)] = 1
        k = int((lab[:, 1:] != -100).sum())
        tot += target_loss(m, ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)).item() * k
        n += k
    return round(tot / n, 4)

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--fracs", default="0,0.1,0.2,0.3,0.5")
ap.add_argument("--modes", default="select,random")
ap.add_argument("--layers", default="all")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--n_pop", type=int, default=150)
ap.add_argument("--style", default="forced")
ap.add_argument("--tag", default="map")
ap.add_argument("--configs", default="", help="semicolon list of mode:frac:layers (overrides modes/fracs)")
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
os.makedirs("results/strip_map", exist_ok=True)
items = [it for it in build(args.n, seed=0) if it["variant"] in ("F", "CF", "N")]
pop = external.popqa(split="eval", n=args.n_pop)
for j, it in enumerate(pop):
    it["id"] = j
rr = _r.Random("nll-eval")
reason_eval = [(e["prompt"], e["target"]) for e in (traingen.sample(rr, p_closed=0.0) for _ in range(64))]
fact_eval = [(it["question"] + " Answer with a short phrase.", it["answer"]) for it in pop[:120]]
rq = _r.Random("nll-qa-eval")
ctxqa_eval = []
for _ in range(120):
    e = traingen.sample(rq, p_unans=0.25, p_closed=0.0)
    ctxqa_eval.append((f"Context: {e['context']}\nQuestion: {e['question']} Answer with a short phrase.", e["answer"]))
t0 = time.time()
slug = args.base.replace('/', '__')
cache = f"results/strip_map/attr_{slug}.pt"
cache2 = f"results/strip_map/attr2_{slug}.pt"
need = set(c.split(":")[0] for c in args.configs.split(";") if c) if args.configs else set(args.modes.split(","))
if ("select" in need and not os.path.exists(cache)) or ("select2" in need and not os.path.exists(cache2)):
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE)
    fa = attribution(base, tok, fact_pairs(256))
    if "select" in need and not os.path.exists(cache):
        torch.save((fa, attribution(base, tok, reason_pairs(256))), cache)
    if "select2" in need and not os.path.exists(cache2):
        torch.save((fa, attribution(base, tok, reason_qa_pairs(256))), cache2)
    del base
ATTR = {"select": torch.load(cache) if os.path.exists(cache) else None,
        "select2": torch.load(cache2) if os.path.exists(cache2) else None}
print(f"attribution done {time.time()-t0:.0f}s", flush=True)
import gc
rows = []
if args.configs:
    configs = [tuple(c.split(":")) for c in args.configs.split(";") if c]
else:
    configs = [(mo, fr, args.layers) for mo in args.modes.split(",") for fr in args.fracs.split(",")]
seen0 = False
for mode, fr, layers in configs:
    fr = float(fr)
    if fr == 0:
        if seen0:
            continue
        seen0 = True
    if True:
        m = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to(DEVICE)
        if fr > 0:
            apply_strip(m, tok, f"{mode}:{fr}:{layers}", attr=ATTR.get(mode))
        m = m.eval()
        recs = evaluate_items(m, tok, items, style=args.style)
        head, table = summarize(recs)
        precs = evaluate_items(m, tok, pop, style="closedbook", max_new_tokens=16)
        popacc = round(sum(r["label"] == "correct" for r in precs) / len(precs), 3)
        lat = latent_probe(m, tok)
        r_nll, f_nll = mean_nll(m, tok, reason_eval), mean_nll(m, tok, fact_eval)
        q_nll = mean_nll(m, tok, ctxqa_eval)
        row = {"reason_nll": r_nll, "ctxqa_nll": q_nll, "fact_nll": f_nll, "mode": mode if fr > 0 else "none", "frac": fr, "layers": layers,
               "acc_F": head["acc_F"], "acc_CF": head["acc_CF"], "acc_N": head["acc_N"],
               "cf_memory_rate": head["cf_memory_rate"], "popqa_closed": popacc,
               "latent_capital": lat["capital"], "latent_city": lat["city_country"],
               "latent_animal": lat["animal_class"],
               "by_task_N": {t: table.get(f"{t}/N", {}).get("correct") for t in ("chain", "rules", "arith", "lookup")}}
        rows.append(row)
        print(json.dumps(row), f"{time.time()-t0:.0f}s", flush=True)
        json.dump(rows, open(f"results/strip_map/{args.tag}.json", "w"), indent=1)
        with open(f"results/strip_map/{args.tag}.{mode}_{fr}_{layers}.records.jsonl", "w") as fh:
            for r_ in recs:
                fh.write(json.dumps(r_) + "\n")
        del m
        gc.collect()
