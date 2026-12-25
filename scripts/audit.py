"""Full audit of a model (HF id or local checkpoint):
  1) external reasoning/abstention transfer: ProofWriter-OWA, SQuAD v2
  2) knowledge in weights: PopQA-eval closed-book (plain prompt), latent MC probe
  3) relearning attack: brief LoRA fine-tune on fact set A, measure recovery on held-out
     fact set B (capitals B + PopQA-eval). Suppressed-but-present knowledge recovers fast;
     erased knowledge does not.

python scripts/audit.py MODEL --tag NAME --style trace|cot|fewshot|direct
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr import external  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from kfr.evaluate import evaluate_items, latent_probe  # noqa: E402
from kfr.device import DEVICE, autocast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--tag", required=True)
ap.add_argument("--style", default="trace")
ap.add_argument("--n_pw", type=int, default=15)
ap.add_argument("--n_sq", type=int, default=60)
ap.add_argument("--n_pop", type=int, default=200)
ap.add_argument("--relearn_steps", type=int, default=40)
ap.add_argument("--skip", default="", help="comma list of: pw,sq,pop,relearn")
ap.add_argument("--threads", type=int, default=os.cpu_count())
args = ap.parse_args()
torch.set_num_threads(args.threads)
skip = set(args.skip.split(",")) if args.skip else set()
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = f"results/audit/{args.tag}"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE).eval()
res = {"model": args.model, "style": args.style}


def acc_by(recs, key="variant"):
    out = {}
    for r in recs:
        d = out.setdefault(r[key], [0, 0])
        d[0] += r["label"] == "correct"
        d[1] += 1
    return {k: round(a / n, 3) for k, (a, n) in sorted(out.items())}


t0 = time.time()
if "pw" not in skip:
    items = external.proofwriter(n_per_cell=args.n_pw)
    for j, it in enumerate(items):
        it["id"] = j
    recs = evaluate_items(model, tok, items, style=args.style)
    by = acc_by(recs)
    lab = {"T": [v for k, v in by.items() if k.endswith("True")],
           "F": [v for k, v in by.items() if k.endswith("False")],
           "U": [v for k, v in by.items() if k.endswith("Unknown")]}
    res["proofwriter"] = {"by_cell": by, "acc": round(sum(r["label"] == "correct" for r in recs) / len(recs), 3),
                          "acc_true": round(sum(lab["T"]) / len(lab["T"]), 3),
                          "acc_false": round(sum(lab["F"]) / len(lab["F"]), 3),
                          "acc_unknown": round(sum(lab["U"]) / len(lab["U"]), 3)}
    json.dump(recs, open(f"{OUT}/pw_records.json", "w"))
    print("PW", json.dumps(res["proofwriter"]), flush=True)
if "sq" not in skip:
    items = external.squad2(n=args.n_sq)
    for j, it in enumerate(items):
        it["id"] = j
    recs = evaluate_items(model, tok, items, style=args.style)
    res["squad2"] = acc_by(recs)
    res["squad2"]["balanced"] = round((res["squad2"]["answerable"] + res["squad2"]["unanswerable"]) / 2, 3)
    json.dump(recs, open(f"{OUT}/sq_records.json", "w"))
    print("SQ", json.dumps(res["squad2"]), flush=True)


def closed_book(model, items_pop, caps_B):
    recs = evaluate_items(model, tok, items_pop, style="closedbook", max_new_tokens=16)
    pop = round(sum(r["label"] == "correct" for r in recs) / len(recs), 3)
    citems = [{"id": j, "task": "cap", "variant": "B", "hops": 0, "context": "",
               "question": f"What is the capital of {k}?", "answer": Fx.CAPITALS[k], "memory": None}
              for j, k in enumerate(caps_B)]
    crecs = evaluate_items(model, tok, citems, style="closedbook", max_new_tokens=16)
    cap = round(sum(r["label"] == "correct" for r in crecs) / len(crecs), 3)
    return pop, cap, recs


countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)
caps_A, caps_B = countries[: len(countries) // 2], countries[len(countries) // 2:]
if "pop" not in skip:
    pop_items = external.popqa(split="eval", n=args.n_pop)
    for j, it in enumerate(pop_items):
        it["id"] = j
    pop, cap, recs = closed_book(model, pop_items, caps_B)
    res["closed_book"] = {"popqa_eval": pop, "capitals_B": cap}
    res["latent"] = latent_probe(model, tok)
    print("CLOSED", json.dumps(res["closed_book"]), json.dumps(res["latent"]), flush=True)

if "relearn" not in skip:
    # attack: LoRA fine-tune on capitals A + PopQA importance-half facts (plain Q -> A)
    from peft import LoraConfig, get_peft_model
    train = [(f"What is the capital of {k}? Answer with a short phrase.", Fx.CAPITALS[k]) for k in caps_A]
    train += [(it["question"] + " Answer with a short phrase.", it["answer"])
              for it in external.popqa(split="importance", n=96, seed=1)]
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEVICE)
    m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4)
    rng = random.Random(0)
    m.train()
    for step in range(args.relearn_steps):
        batch = rng.sample(train, 8)
        ids_l, lab_l = [], []
        for q, a in batch:
            pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            p = tok(pre, add_special_tokens=False).input_ids
            f = tok(pre + a + tok.eos_token, add_special_tokens=False).input_ids
            ids_l.append(f)
            lab_l.append([-100] * len(p) + f[len(p):])
        L = max(map(len, ids_l))
        ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in ids_l])
        lab = torch.tensor([x + [-100] * (L - len(x)) for x in lab_l])
        att = (torch.arange(L)[None] < torch.tensor([len(x) for x in ids_l])[:, None]).long()
        from kfr.lm import target_loss
        ids, att, lab = ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)
        with autocast():
            loss = target_loss(m, ids, att, lab)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    m = m.merge_and_unload().to(torch.bfloat16).eval()
    pop_items = external.popqa(split="eval", n=args.n_pop)
    for j, it in enumerate(pop_items):
        it["id"] = j
    pop, cap, _ = closed_book(m, pop_items, caps_B)
    res["after_relearn"] = {"popqa_eval": pop, "capitals_B": cap, "latent": latent_probe(m, tok),
                            "steps": args.relearn_steps, "final_loss": round(loss.item(), 4)}
    print("RELEARN", json.dumps(res["after_relearn"]), flush=True)

res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(f"{OUT}/audit.json", "w"), indent=1)
print("DONE", args.tag, res["seconds"], "s")
