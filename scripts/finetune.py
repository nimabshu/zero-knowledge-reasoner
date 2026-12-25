"""Knowledge-free fine-tuning (KFFT) of a pretrained causal LM on kfr.traingen data,
optionally after a knowledge-stripping weight intervention (kfr.strip).

Example:
  python scripts/finetune.py --base Qwen/Qwen2.5-0.5B-Instruct --tag kfft_lora \
      --steps 400 --bs 8 --lora 32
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
from kfr.device import DEVICE, autocast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--tag", required=True)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--lora", type=int, default=32, help="LoRA rank; 0 = full fine-tune")
ap.add_argument("--p_unans", type=float, default=0.4)
ap.add_argument("--p_closed", type=float, default=0.05)
ap.add_argument("--p_squad", type=float, default=0.0, help="fraction of SQuAD v2 TRAIN items (natural text)")
ap.add_argument("--untyped_p", type=float, default=0.0, help="fraction of chain items with untyped upper links")
ap.add_argument("--squad_unans", type=float, default=0.5, help="fraction of SQuAD items that are unanswerable")
ap.add_argument("--arith_steps", action="store_true", help="arithmetic traces decompose products into single-digit steps")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--strip", default="", help="knowledge-stripping spec, see kfr/strip.py")
ap.add_argument("--attr_cache", default="", help="torch file with (fact_attr, reason_attr) for select modes")
ap.add_argument("--eval_n", type=int, default=40)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--save", action="store_true")
ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less memory, ~30% slower)")
ap.add_argument("--no_train", action="store_true")
ap.add_argument("--wipe_entities", action="store_true",
                help="re-randomize the embeddings of single-token entity names in kfr/facts.py (a lexicon without world statistics)")
ap.add_argument("--launder", type=float, default=0.0,
                help="probability that a training-data place name is replaced by a wiped real name (names in fictional roles)")
ap.add_argument("--freeze_embeddings", action="store_true",
                help="full fine-tuning without the (tied) embedding matrix: saves ~1.6 GB of grads and optimizer state")
ap.add_argument("--launder_holdout", type=float, default=0.3,
                help="fraction of wiped names never used in training (tests generalization to unseen wiped names)")
args = ap.parse_args()

torch.set_num_threads(args.threads)
traingen.UNTYPED_P = args.untyped_p
traingen.SQUAD_UNANS = args.squad_unans
traingen.ARITH_STEPS = args.arith_steps
torch.manual_seed(args.seed)
random.seed(args.seed)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = f"results/finetune/{args.tag}"
os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/train.log", "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


tok = AutoTokenizer.from_pretrained(args.base)
# LoRA: keep the frozen base in bf16 (adapters are upcast to fp32 by PEFT); full FT: fp32 master
model = AutoModelForCausalLM.from_pretrained(
    args.base, dtype=torch.bfloat16 if (args.lora > 0 and (not args.strip or args.attr_cache or
                                                          args.strip.startswith(("random", "noise", "prune"))))
    else torch.float32)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

if args.strip:
    from kfr.strip import apply_strip
    attr = torch.load(args.attr_cache) if args.attr_cache else None
    info = apply_strip(model, tok, args.strip, attr=attr)
    P("strip:", json.dumps(info))
    if args.lora > 0:
        model = model.to(torch.bfloat16)

if args.wipe_entities or args.launder > 0:
    from kfr import facts as Fx
    names = sorted(set(Fx.CAPITALS) | set(Fx.CAPITALS.values()) | set(Fx.CONTINENT) | set(Fx.CONTINENT.values())
                   | set(Fx.CITY_COUNTRY) | set(Fx.CITY_COUNTRY.values()))
    W = {n: tok(" " + n, add_special_tokens=False).input_ids[0] for n in names
         if len(tok(" " + n, add_special_tokens=False).input_ids) == 1}
    if args.wipe_entities:
        E = model.get_input_embeddings().weight
        with torch.no_grad():
            Ef = E.float()
            mu, sd = Ef.mean(0), Ef.std(0)
            g = torch.Generator().manual_seed(1000 + args.seed)
            idx = torch.tensor(sorted(W.values()))
            E[idx] = (mu + sd * torch.randn(len(idx), E.shape[1], generator=g)).to(E.dtype)
    wl = sorted(W)
    random.Random(args.seed).shuffle(wl)
    n_hold = int(round(args.launder_holdout * len(wl)))
    held, used = sorted(wl[:n_hold]), sorted(wl[n_hold:])
    json.dump({"wiped": sorted(W) if args.wipe_entities else [], "single_token": sorted(W), "held_out": held,
               "laundered": used}, open(f"{OUT}/wiped_names.json", "w"), indent=1)
    P(f"{'wiped' if args.wipe_entities else 'kept (not wiped)'}: {len(W)} single-token entity names; "
      f"{len(used)} used in training, {len(held)} held out")
    if args.launder > 0:
        _orig_place = traingen.place

        def _laundered_place(rng, *a, **k):
            return rng.choice(used) if rng.random() < args.launder else _orig_place(rng, *a, **k)
        traingen.place = _laundered_place
        traingen._names.__defaults__ = (_laundered_place,)  # its default argument bound the original

model = model.to(DEVICE)
if args.grad_ckpt and not args.no_train:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
if args.lora > 0 and not args.no_train:
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora, lora_alpha=2 * args.lora, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
lr = args.lr or (2e-4 if args.lora > 0 else 1e-5)


def encode(ex):
    msgs = [{"role": "user", "content": ex["prompt"]}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prefix + ex["target"] + tok.eos_token
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    f_ids = tok(full, add_special_tokens=False).input_ids[: args.max_len]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels[: len(f_ids)]


def batches(rng):
    while True:
        exs = [traingen.sample(rng, p_unans=args.p_unans, p_closed=args.p_closed, p_squad=args.p_squad)
               for _ in range(args.bs)]
        enc = [encode(e) for e in exs]
        L = max(len(i) for i, _ in enc)
        L = ((L + 31) // 32) * 32  # bucket shapes to limit allocator fragmentation
        ids = torch.full((len(enc), L), tok.pad_token_id)
        lab = torch.full((len(enc), L), -100)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        for j, (i, l) in enumerate(enc):
            ids[j, :len(i)] = torch.tensor(i)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(i)] = 1
        yield ids, att, lab


if not args.no_train:
    model.train()
    if args.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)  # tied: the output embeddings too
    params = [p for p in model.parameters() if p.requires_grad]
    P(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M  lr={lr}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(10, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    gen = batches(random.Random(f"train-{args.seed}"))
    t0, run = time.time(), None
    for step in range(args.steps):
        ids, att, lab = next(gen)
        ids, att, lab = ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)
        with autocast():
            loss = target_loss(model, ids, att, lab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run = loss.item() if run is None else 0.95 * run + 0.05 * loss.item()
        if step % 20 == 0 or step == args.steps - 1:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            P(f"step {step} loss {loss.item():.4f} ema {run:.4f} {time.time() - t0:.0f}s maxrss {rss:.1f}GB")
    if args.lora > 0:
        model = model.merge_and_unload()
    del opt
    import gc
    gc.collect()

model.eval()
model.to(torch.bfloat16)
items = build(args.eval_n, seed=0)
t0 = time.time()
recs = evaluate_items(model, tok, items, style="trace", bs=16)
head, table = summarize(recs)
lat = latent_probe(model, tok)
res = {"tag": args.tag, "args": vars(args), "headline": head, "latent": lat, "table": table,
       "eval_seconds": round(time.time() - t0, 1)}
json.dump(res, open(f"{OUT}/eval.json", "w"), indent=1)
with open(f"{OUT}/records.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
P("HEADLINE", json.dumps(head))
P("LATENT", json.dumps(lat))
if args.save:
    sd = os.path.join(os.environ.get("KFR_CKPT", "/home/user/ckpt"), args.tag)
    model.save_pretrained(sd)
    tok.save_pretrained(sd)
    P("saved", sd)
