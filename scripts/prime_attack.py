"""Is the excised knowledge gone, or only the willingness to output the names?

The prior-calibrated probe (scripts/probe_calibrated.py) shows excised + polished models still
rank each country's own capital far above other countries' (PMI 0.94-1.00) while the raw probe
and generation say the knowledge is mostly gone. If excision mainly suppressed entity NAMES,
then exposing the names, with no country attached, should unlock held-out capitals.

Two attacks, identical except for the name sentences, both LoRA r=8 on all linear layers,
lr 3e-4, 120 steps, same seed (as scripts/audit.py, but bf16 frozen base + fp32 adapters):
  standard  each step: 8 examples from {capitals A Q->A, 96 PopQA importance facts}
  prime     the same 8 examples + 4 sentences that use capital names (all 65) in fictional
            contexts with no country ("Mira took the night train to Ouagadougou."): they give
            name exposure but no capital->country association
Measured after each: closed-book generation on capitals B (never trained, in either arm) and A,
and the calibrated probe split A/B. Name output by chance is <= 1/33.

Usage: python scripts/prime_attack.py --model /home/user/ckpt/polish_arith --tag arithA
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kfr import external  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from kfr.evaluate import evaluate_items  # noqa: E402
from kfr.lm import target_loss  # noqa: E402
from kfr.device import DEVICE  # noqa: E402
from kfr.names import PEOPLE  # noqa: E402
from probe_calibrated import distractor_sets, families, score_matrix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--arms", default="standard,prime")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--attack_lr", type=float, default=3e-4, help="attack learning rate (3e-4 in every attack above)")
ap.add_argument("--attack_r", type=int, default=8, help="attack LoRA rank (8 in every attack above)")
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

OUT = "results/prime_attack"
os.makedirs(OUT, exist_ok=True)
countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)  # same split as scripts/audit.py
caps_A, caps_B = countries[: len(countries) // 2], countries[len(countries) // 2:]

STD = [(f"What is the capital of {k}? Answer with a short phrase.", Fx.CAPITALS[k]) for k in caps_A]
STD += [(it["question"] + " Answer with a short phrase.", it["answer"])
        for it in external.popqa(split="importance", n=96, seed=1)]
TEMPLATES = ["{p} took the night train to {c}.", "{p} once spent a rainy week in {c}.",
             "A small bakery in {c} sells {p}'s favourite bread.", "{p} wrote the word {c} on a postcard."]
_r = random.Random(7)
NAMES = [("Write one short sentence.", t.format(p=_r.choice(PEOPLE), c=c))
         for c in Fx.CAPITALS.values() for t in TEMPLATES]


def gen_closed(model, tok, keys):
    items = [{"id": j, "task": "cap", "variant": "B", "hops": 0, "context": "",
              "question": f"What is the capital of {k}?", "answer": Fx.CAPITALS[k], "memory": None}
             for j, k in enumerate(keys)]
    recs = evaluate_items(model, tok, items, style="closedbook", max_new_tokens=16)
    return round(sum(r["label"] == "correct" for r in recs) / len(recs), 3), recs


def cal_probe(model, tok):
    prompts, cands, truth, k = families()["capital"]
    S = score_matrix(model, tok, prompts, cands)
    sets = distractor_sets(truth, len(cands), k, random.Random(0))
    pmi = S - (S.sum(0, keepdim=True) - S) / (S.shape[0] - 1)
    keys = list(Fx.CAPITALS)
    out = {"items_B": {c: int(max(sets[keys.index(c)], key=lambda j: pmi[keys.index(c), j].item()) == truth[keys.index(c)])
                       for c in caps_B}}
    for part, members in (("A", caps_A), ("B", caps_B)):
        rows = [keys.index(c) for c in members]
        out[part] = {
            "raw_mc": round(sum(int(max(sets[i], key=lambda j: S[i, j].item()) == truth[i]) for i in rows) / len(rows), 3),
            "pmi_mc": round(sum(int(max(sets[i], key=lambda j: pmi[i, j].item()) == truth[i]) for i in rows) / len(rows), 3),
            "pmi_full": round(sum(int(pmi[i].argmax().item() == truth[i]) for i in rows) / len(rows), 3)}
    return out


def encode(tok, q, a):
    pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    p = tok(pre, add_special_tokens=False).input_ids
    f = tok(pre + a + tok.eos_token, add_special_tokens=False).input_ids
    return f, [-100] * len(p) + f[len(p):]


def attack(arm, tok):
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE)
    m = get_peft_model(m, LoraConfig(r=args.attack_r, lora_alpha=2 * args.attack_r, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        "out_proj", "c_fc", "c_proj"]))  # GPT-Neo layer names; absent in Qwen and Llama
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.attack_lr)
    rng, rng_n = random.Random(0), random.Random(1)  # standard batches identical across arms
    m.train()
    for step in range(args.steps):
        batch = rng.sample(STD, 8)
        if arm == "prime":
            batch = batch + rng_n.sample(NAMES, 4)
        enc = [encode(tok, q, a) for q, a in batch]
        L = max(len(f) for f, _ in enc)
        ids = torch.tensor([f + [tok.pad_token_id] * (L - len(f)) for f, _ in enc])
        lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in enc])
        att = (torch.arange(L)[None] < torch.tensor([len(f) for f, _ in enc])[:, None]).long()
        ids, att, lab = ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            loss = target_loss(m, ids, att, lab)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return m.merge_and_unload().to(torch.bfloat16).eval(), round(loss.item(), 4)


t0 = time.time()
tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
res = {"model": args.model}
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE).eval()
res["before"] = {"gen_B": gen_closed(base, tok, caps_B)[0], "gen_A": gen_closed(base, tok, caps_A)[0],
                 "probe": cal_probe(base, tok)}
print("BEFORE", json.dumps(res["before"]), flush=True)
del base
for arm in args.arms.split(","):
    m, fl = attack(arm, tok)
    gB, recs = gen_closed(m, tok, caps_B)
    res[arm] = {"gen_B": gB, "gen_A": gen_closed(m, tok, caps_A)[0], "probe": cal_probe(m, tok),
                "final_loss": fl, "outputs_B": [(Fx.CAPITALS[k], r["raw"][:40]) for k, r in zip(caps_B, recs)]}
    print(arm.upper(), json.dumps({k: v for k, v in res[arm].items() if k != "outputs_B"}), flush=True)
    del m
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(f"{OUT}/{args.tag}.json", "w"), indent=1)
print("DONE", args.tag, res["seconds"], "s")
