"""Iterative knowledge excision: repeat {attribute -> prune k% fact-selective MLP neurons ->
heal with knowledge-free fine-tuning} for R rounds. Hypothesis: healing on knowledge-free data
re-routes in-context processing away from fact-carrying neurons (facts are never rehearsed),
so each round can remove more knowledge than one-shot pruning before function collapses.

Healing uses LoRA (r=32, all linear layers) on a bf16 copy, merged after each round; the merged
weights of pruned neurons are re-zeroed, so excision is permanent across rounds.

python scripts/iterative_excision.py --rounds 4 --per_round 0.05 --heal_steps 100 --tag iter5x4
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
from kfr.strip import _layers, attribution, fact_pairs, reason_qa_pairs  # noqa: E402
from kfr.device import DEVICE, autocast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--tag", required=True)
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--per_round", type=float, default=0.05)
ap.add_argument("--heal_steps", type=int, default=100)
ap.add_argument("--final_heal_steps", type=int, default=200)
ap.add_argument("--n_attr", type=int, default=128)
ap.add_argument("--eval_n", type=int, default=20)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--control", default="select2", help="select2 or random")
ap.add_argument("--seed", type=int, default=0, help="seeds LoRA init, healing data and attribution sets")
ap.add_argument("--teacher", default="", help="checkpoint to distill from during healing (KL on all positions)")
ap.add_argument("--kd_weight", type=float, default=1.0)
ap.add_argument("--heal_bs", type=int, default=0, help="healing batch size (default: --bs)")
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
torch.manual_seed(args.seed)
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = f"results/iterative/{args.tag}"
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
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE)
layers = _layers(model)
dead = [torch.zeros(l.mlp.down_proj.in_features, dtype=torch.bool) for l in layers]
g = torch.Generator().manual_seed(args.seed)


@torch.no_grad()
def apply_mask(m):
    for li, l in enumerate(_layers(m)):
        idx = dead[li].nonzero().flatten().to(l.mlp.gate_proj.weight.device)
        if len(idx):
            l.mlp.gate_proj.weight[idx, :] = 0
            l.mlp.up_proj.weight[idx, :] = 0
            l.mlp.down_proj.weight[:, idx] = 0


def encode(ex):
    prefix = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    f_ids = tok(prefix + ex["target"] + tok.eos_token, add_special_tokens=False).input_ids[:384]
    return f_ids, ([-100] * len(p_ids) + f_ids[len(p_ids):])[:len(f_ids)]


TEACHER = None
if args.teacher:
    TEACHER = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(DEVICE).eval()
    for p_ in TEACHER.parameters():
        p_.requires_grad_(False)


def kd_loss(student, ids, att, lab):
    """SFT loss on targets + KL(teacher || student) over every non-pad position, with logits
    computed only at kept positions (152k vocabulary)."""
    import torch.nn.functional as F_
    base_s = student.get_base_model() if hasattr(student, "get_base_model") else student
    hs = base_s.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    keep = att[:, 1:].bool()
    with torch.no_grad():
        ht = TEACHER.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][keep]
        lt = TEACHER.lm_head(ht).float()
        pt = torch.softmax(lt, -1)
        lpt = torch.log_softmax(lt, -1)
        del lt
    ls = base_s.lm_head(hs[keep]).float()
    lps = torch.log_softmax(ls, -1)
    kl = (pt * (lpt - lps)).sum(-1).mean()
    tgt = lab[:, 1:][keep]
    m = tgt != -100
    sft = F_.nll_loss(lps[m], tgt[m]) if m.any() else torch.zeros(())
    return sft + args.kd_weight * kl


def heal(m, steps, seed):
    if steps <= 0:
        return m
    m = m.to(torch.bfloat16)
    pm = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4)
    warm = 10
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                            0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = random.Random(f"heal-{seed}" if args.seed == 0 else f"heal-{seed}-s{args.seed}")
    pm.train()
    hbs = args.heal_bs or args.bs
    for step in range(steps):
        enc = [encode(traingen.sample(rng)) for _ in range(hbs)]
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
            loss = kd_loss(pm, ids, att, lab) if TEACHER is not None else target_loss(pm, ids, att, lab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            P(f"   heal step {step} loss {loss.item():.4f}")
    m = pm.merge_and_unload()
    apply_mask(m)  # LoRA may have revived pruned neurons; excision is permanent
    return m.to(torch.float32)


def quick_eval(m, label):
    m = m.to(torch.bfloat16).eval()
    items = build(args.eval_n, seed=0)
    recs = evaluate_items(m, tok, items, style="trace")
    head, _ = summarize(recs)
    lat = latent_probe(m, tok)
    row = {"stage": label, "dead_frac": round(float(sum(d.sum() for d in dead) / sum(d.numel() for d in dead)), 4),
           "acc_F": head["acc_F"], "acc_CF": head["acc_CF"], "acc_N": head["acc_N"],
           "abstain_MISS_N": head["abstain_MISS_N"], "abstain_MISS_F": head["abstain_MISS_F"],
           "false_abstain": head["false_abstain"], "closed_abstain": head["closed_abstain"],
           "latent_capital": lat["capital"], "latent_city": lat["city_country"], "latent_animal": lat["animal_class"]}
    P("EVAL", json.dumps(row))
    return m.to(torch.float32), row


rows = []
t0 = time.time()
for r in range(args.rounds):
    P(f"== round {r} {time.time() - t0:.0f}s")
    alive_counts = []
    if args.control == "select2":
        model.train(False)
        fa = attribution(model, tok, fact_pairs(args.n_attr, seed=r + 100 * args.seed))
        ra = attribution(model, tok, reason_qa_pairs(args.n_attr, seed=r + 100 * args.seed))
    for li, l in enumerate(layers if r == 0 else _layers(model)):
        n = dead[li].numel()
        k = int(args.per_round * n)
        if args.control == "select2":
            f = fa[li] / (fa[li].sum() + 1e-12)
            q = ra[li] / (ra[li].sum() + 1e-12)
            score = (f + 1e-9) / (q + 1e-9)
        else:
            score = torch.rand(n, generator=g)
        score[dead[li]] = -1.0  # never re-select dead neurons
        idx = torch.topk(score, k).indices
        dead[li][idx] = True
        alive_counts.append(int((~dead[li]).sum()))
    apply_mask(model)
    P(f"   pruned; dead fraction {float(sum(d.sum() for d in dead) / sum(d.numel() for d in dead)):.3f}")
    model = heal(model, args.heal_steps if r < args.rounds - 1 else args.final_heal_steps, seed=r)
    model, row = quick_eval(model, f"round{r}")
    rows.append(row)
    json.dump({"args": vars(args), "rows": rows}, open(f"{OUT}/summary.json", "w"), indent=1)
sd = os.path.join(os.environ.get("KFR_CKPT", "/home/user/ckpt"), args.tag)
model.to(torch.bfloat16).save_pretrained(sd)
tok.save_pretrained(sd)
P("saved", sd, f"{time.time() - t0:.0f}s")
