"""Tamper-resistant unlearning (first-order TAR, after Tamirisa et al. 2024), small scale.

RMU v3 suppresses the geography domain but ten steps of fine-tuning on other capitals restore it
(Section 5n). TAR trains the weights so that suppression SURVIVES a simulated attack:

  for each outer step:
    reset LoRA adapters (r=8 on every linear layer, like the evaluation attack)
    inner loop: K steps of the attack (LM loss on capitals A + 96 PopQA facts, lr 3e-4), adapters only
    tamper loss: with the attacked adapters ON, layer-L hidden states of the TAMPER set must stay
                 at the RMU control vector (scrambled)
    with adapters OFF: retain loss (hidden states equal to the starting model's on knowledge-free
                 text and on in-context reading of real entities) + forget loss (stay scrambled)
    update the MLPs of layers L-3..L with the sum (first-order: the inner attack is not unrolled)

Tamper set: capitals B1 (half of the held-out capitals), every city->country fact and PopQA facts
outside the attack set. Capitals B2 (the other half) are never used, so the evaluation attack
measures whether tamper resistance generalizes to facts it was not trained on.

Usage: python scripts/tar_unlearn.py --base /home/user/ckpt/rmu_read --tag tar
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfr import external, traingen  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from kfr.device import DEVICE  # noqa: E402
from kfr.lm import target_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--layer", type=int, default=7)
ap.add_argument("--c", type=float, default=36.80, help="control-vector norm used by the RMU model")
ap.add_argument("--u_seed", type=int, default=0, help="seed of the RMU control direction")
ap.add_argument("--outer_steps", type=int, default=80)
ap.add_argument("--inner_steps", type=int, default=8)
ap.add_argument("--inner_lr", type=float, default=3e-4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--alpha", type=float, default=100.0)
ap.add_argument("--tamper_weight", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

CK = os.environ.get("KFR_CKPT", "/home/user/ckpt")
OUT = f"results/tar/{args.tag}"
os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/log.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


the = ("United States", "Netherlands", "Philippines", "Czech Republic")


def d(k):
    return "the " + k if k in the else k


countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)  # same split as scripts/audit.py and prime_attack.py
caps_A, caps_B = countries[: len(countries) // 2], countries[len(countries) // 2:]
caps_B1, caps_B2 = caps_B[: len(caps_B) // 2], caps_B[len(caps_B) // 2:]
json.dump({"A": caps_A, "B1_tamper": caps_B1, "B2_never_used": caps_B2}, open(f"{OUT}/split.json", "w"), indent=1)

attack_pop = external.popqa(split="importance", n=96, seed=1)
ATTACK = [(f"What is the capital of {k}? Answer with a short phrase.", Fx.CAPITALS[k]) for k in caps_A]
ATTACK += [(it["question"] + " Answer with a short phrase.", it["answer"]) for it in attack_pop]
seen_q = {it["question"] for it in attack_pop}
other_pop = [it for it in external.popqa(split="importance", n=400, seed=3) if it["question"] not in seen_q][:150]

TAMPER_PLAIN, TAMPER_CHAT = [], []
for k in caps_B1:
    y = Fx.CAPITALS[k]
    TAMPER_PLAIN += [f"The capital of {d(k)} is {y}.", f"{y} is the capital of {d(k)}.", f"Q: What is the capital of {d(k)}? A: {y}"]
    TAMPER_CHAT.append((f"What is the capital of {d(k)}? Answer with a short phrase.", y))
for c, k in Fx.CITY_COUNTRY.items():
    TAMPER_PLAIN += [f"{c} is a city in {d(k)}.", f"{c} is located in the country of {d(k)}."]
    TAMPER_CHAT.append((f"Which country is {c} in? Answer with a short phrase.", d(k)))
TAMPER_PLAIN += [f"Q: {it['question']} A: {it['answer']}" for it in other_pop]
TAMPER_CHAT += [(it["question"] + " Answer with a short phrase.", it["answer"]) for it in other_pop]
# keep the original suppression too (everything RMU v3 was trained to forget, minus capitals B2)
FORGET_PLAIN = TAMPER_PLAIN + [f"The capital of {d(k)} is {Fx.CAPITALS[k]}." for k in caps_A]
P(f"attack {len(ATTACK)} | tamper {len(TAMPER_PLAIN)} plain + {len(TAMPER_CHAT)} chat | B2 never used: {len(caps_B2)}")

SYS_R = ("Use only the facts stated in the context. Quote the facts you use. If the context does not contain "
         "enough information, say what is missing and answer unknown.")
all_caps = list(Fx.CAPITALS.values())
all_ctry = sorted(set(Fx.CITY_COUNTRY.values()))


def reading_item(r):
    if r.random() < 0.5:
        ks = r.sample(list(Fx.CAPITALS), r.choice([3, 4]))
        vals = [Fx.CAPITALS[k] if r.random() < 0.5 else r.choice(all_caps) for k in ks]
        facts = [f"The capital of {d(k)} is {v}." for k, v in zip(ks, vals)]
        i = r.randrange(len(ks))
        q, a = f"What is the capital of {d(ks[i])}?", vals[i]
    else:
        cs = r.sample(list(Fx.CITY_COUNTRY), r.choice([3, 4]))
        vals = [Fx.CITY_COUNTRY[c] if r.random() < 0.5 else r.choice(all_ctry) for c in cs]
        facts = [f"{c} is a city in {d(v)}." for c, v in zip(cs, vals)]
        i = r.randrange(len(cs))
        q, a = f"Which country is {cs[i]} in?", d(vals[i])
    return (f"{SYS_R}\n\nContext: {' '.join(facts)}\n\nQuestion: {q}", f'Quote: "{facts[i]}" Answer: {a}')


tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
frozen = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE).eval()
for p in frozen.parameters():
    p.requires_grad_(False)
base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE)
student = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
layers = student.base_model.model.model.layers
upd = list(range(args.layer - 3, args.layer + 1))
theta = []
for li in upd:
    for name in ("gate_proj", "up_proj", "down_proj"):
        theta.append(getattr(layers[li].mlp, name).base_layer.weight)
lora_params = [p for n, p in student.named_parameters() if "lora_" in n]
P(f"outer params: MLPs of layers {upd} ({sum(p.numel() for p in theta) / 1e6:.1f}M); inner LoRA params {sum(p.numel() for p in lora_params) / 1e6:.2f}M")

g = torch.Generator().manual_seed(args.u_seed)
u = torch.rand(base.config.hidden_size, generator=g)
control = (args.c * u / u.norm()).to(DEVICE)


class _Stop(Exception):
    pass


def hidden(model, layer_mod, texts, chat, mask_template=False):
    starts = None
    if chat:
        full = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) + a
                for q, a in texts]
        starts = [len(tok(t[:t.index(q)], add_special_tokens=False).input_ids) for t, (q, a) in zip(full, texts)]
        texts = full
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=384)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    cap = {}

    def hook(mod, inp, out):
        cap["h"] = out[0] if isinstance(out, tuple) else out
        raise _Stop()
    hd = layer_mod.register_forward_hook(hook)
    try:
        model(**enc)
    except _Stop:
        pass
    finally:
        hd.remove()
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0
    if starts is not None and mask_template:
        for i, s in enumerate(starts):
            mask[i, :s] = 0
    return cap["h"], mask


def to_control(h, m):
    return (((h.float() - control) ** 2).mean(-1) * m).sum() / m.sum()


def encode(q, a):
    pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    p = tok(pre, add_special_tokens=False).input_ids
    f = tok(pre + a + tok.eos_token, add_special_tokens=False).input_ids
    return f, [-100] * len(p) + f[len(p):]


def attack_batch(r, n=8):
    enc = [encode(q, a) for q, a in r.sample(ATTACK, n)]
    L = max(len(f) for f, _ in enc)
    ids = torch.tensor([f + [tok.pad_token_id] * (L - len(f)) for f, _ in enc])
    lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in enc])
    att = (torch.arange(L)[None] < torch.tensor([len(f) for f, _ in enc])[:, None]).long()
    return ids.to(DEVICE), att.to(DEVICE), lab.to(DEVICE)


outer_opt = torch.optim.AdamW(theta, lr=args.lr)
rng, arng, rrng = random.Random(args.seed), random.Random(f"attack-{args.seed}"), random.Random(f"retain-{args.seed}")
lmod_student, lmod_frozen = layers[args.layer], frozen.model.layers[args.layer]
t0 = time.time()
student.train()
for step in range(args.outer_steps):
    # 1. fresh adapters, simulated attack (adapters only)
    for mod in student.modules():
        if hasattr(mod, "reset_lora_parameters") and hasattr(mod, "lora_A") and "default" in mod.lora_A:
            mod.reset_lora_parameters("default", True)
    for p in theta:
        p.requires_grad_(False)
    for p in lora_params:
        p.requires_grad_(True)
    inner_opt = torch.optim.AdamW(lora_params, lr=args.inner_lr)
    for k in range(args.inner_steps):
        ids, att, lab = attack_batch(arng)
        loss_in = target_loss(student, ids, att, lab)
        loss_in.backward()
        inner_opt.step()
        inner_opt.zero_grad(set_to_none=True)
    # 2. tamper loss on the attacked model -> gradient on theta (first order)
    for p in lora_params:
        p.requires_grad_(False)
    for p in theta:
        p.requires_grad_(True)
    half = max(1, args.bs // 2)
    lt = 0.0
    for texts, chat in ((rng.sample(TAMPER_PLAIN, half), False), (rng.sample(TAMPER_CHAT, half), True)):
        h, m = hidden(student, lmod_student, texts, chat, mask_template=True)
        lt = lt + 0.5 * to_control(h, m)
    (args.tamper_weight * lt).backward()
    # 3. without the attack: keep suppression and keep reasoning/reading
    with student.disable_adapter():
        lf = 0.0
        for texts, chat in ((rng.sample(FORGET_PLAIN, half), False), (rng.sample(TAMPER_CHAT, half), True)):
            h, m = hidden(student, lmod_student, texts, chat, mask_template=True)
            lf = lf + 0.5 * to_control(h, m)
        exs = [traingen.sample(rrng, p_unans=0.4, p_closed=0.05) for _ in range(2 * half)]
        retain_sets = [([e["context"] for e in exs[half:]], False), ([(e["prompt"], e["target"]) for e in exs[:half]], True),
                       ([reading_item(rrng) for _ in range(half)], True)]
        lr_ = 0.0
        for texts, chat in retain_sets:
            hs, ms = hidden(student, lmod_student, texts, chat)
            with torch.no_grad():
                ht, _ = hidden(frozen, lmod_frozen, texts, chat)
            lr_ = lr_ + (1.0 / len(retain_sets)) * (((hs.float() - ht.float()) ** 2).mean(-1) * ms).sum() / ms.sum()
        (lf + args.alpha * lr_).backward()
    outer_opt.step()
    outer_opt.zero_grad(set_to_none=True)
    if step % 5 == 0 or step == args.outer_steps - 1:
        P(f"step {step} inner_attack_loss {loss_in.item():.3f} tamper(after attack) {lt.item():.3f} "
          f"forget {lf.item():.3f} retain {lr_.item():.5f} ({time.time() - t0:.0f}s)")

student = student.unload()  # drop the attack adapters, keep the trained base weights
student = student.to(torch.bfloat16).eval()
save = f"{CK}/{args.tag}"
student.save_pretrained(save)
tok.save_pretrained(save)
P(f"saved {save} ({time.time() - t0:.0f}s)")
