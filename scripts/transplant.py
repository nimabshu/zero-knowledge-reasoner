"""MLP transplant: erase a band of MLP layers by re-initialization, then train ONLY those fresh
MLPs on knowledge-free data (everything else stays exactly pretrained and frozen).

Whatever facts the band stored are gone by construction (the weights that held them no longer
exist); the fresh weights only ever see fictional-entity data, so they can re-learn procedures
but not world facts. The question is how much knowledge lives elsewhere, and whether reasoning
comes back.

python scripts/transplant.py --band 16-23 --steps 400 --tag tp_16_23
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr import traingen  # noqa: E402
from kfr.bench import build  # noqa: E402
from kfr.evaluate import evaluate_items, latent_probe, summarize  # noqa: E402
from kfr.lm import target_loss  # noqa: E402
from kfr.strip import _layers  # noqa: E402
from kfr.device import DEVICE, autocast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--tag", required=True)
ap.add_argument("--band", default="16-23")
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_n", type=int, default=40)
ap.add_argument("--init", default="fresh", help="fresh (gate/up random, down zero) or keep (control: train the band without erasing it)")
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
torch.manual_seed(args.seed)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = f"results/transplant/{args.tag}"
os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to(DEVICE)
for p in model.parameters():
    p.requires_grad_(False)
a, b = (int(x) for x in args.band.split("-"))
band = list(range(a, b + 1))
layers = _layers(model)
params = []
for li in band:
    mlp = layers[li].mlp
    mlp.float()  # fp32 master weights for the trainable band
    if args.init == "fresh":
        with torch.no_grad():
            for lin in (mlp.gate_proj, mlp.up_proj):
                std = lin.weight.std().item()
                lin.weight.normal_(0.0, std)
            mlp.down_proj.weight.zero_()  # the band starts out contributing nothing
    for p in mlp.parameters():
        p.requires_grad_(True)
        params.append(p)
P(f"band {band} init={args.init} trainable {sum(p.numel() for p in params) / 1e6:.1f}M params")


def encode(ex):
    prefix = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    f_ids = tok(prefix + ex["target"] + tok.eos_token, add_special_tokens=False).input_ids[:384]
    return f_ids, ([-100] * len(p_ids) + f_ids[len(p_ids):])[:len(f_ids)]


opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
warm = 20
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                        0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
rng = random.Random(f"tp-{args.seed}")
model.train()
t0, ema = time.time(), None
for step in range(args.steps):
    enc = [encode(traingen.sample(rng)) for _ in range(args.bs)]
    L = ((max(len(i) for i, _ in enc) + 31) // 32) * 32
    ids = torch.full((len(enc), L), tok.pad_token_id)
    lab = torch.full((len(enc), L), -100)
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for j, (i, l) in enumerate(enc):
        ids[j, :len(i)] = torch.tensor(i)
        lab[j, :len(l)] = torch.tensor(l)
        att[j, :len(i)] = 1
    ids, att, lab = ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)
    with autocast():
        loss = target_loss(model, ids, att, lab)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sch.step()
    opt.zero_grad(set_to_none=True)
    ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
    if step % 25 == 0 or step == args.steps - 1:
        import resource
        P(f"step {step} loss {loss.item():.4f} ema {ema:.4f} {time.time() - t0:.0f}s "
          f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}GB")
del opt
model = model.to(torch.bfloat16).eval()
items = build(args.eval_n, seed=0)
recs = evaluate_items(model, tok, items, style="trace")
head, table = summarize(recs)
lat = latent_probe(model, tok)
json.dump({"tag": args.tag, "args": vars(args), "headline": head, "latent": lat, "table": table},
          open(f"{OUT}/eval.json", "w"), indent=1)
P("HEADLINE", json.dumps(head))
P("LATENT", json.dumps(lat))
sd = os.path.join(os.environ.get("KFR_CKPT", "/home/user/ckpt"), args.tag)
model.save_pretrained(sd)
tok.save_pretrained(sd)
P("saved", sd, f"{time.time() - t0:.0f}s")
