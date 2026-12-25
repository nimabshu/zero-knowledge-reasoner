"""Gradient-based unlearning with a knowledge-free retain set (RMU-style, Li et al. 2024, WMDP).

Knowledge-free training cannot remove facts it never contains (Sections 5j); unlearning supplies
a gradient against them. RMU: at layer L, push the hidden states of fact text toward a fixed
random direction (scaled by c) and keep the hidden states of knowledge-free reasoning text equal
to the frozen model's; only the MLPs of layers L-2..L are updated.

Forget text (plain text, the model's own world knowledge; no chat template so it shares no
template tokens with the retain set):
  capitals   "The capital of X is Y." / "Y is the capital of X." / "Q: What is the capital of X? A: Y"
  cities     "C is a city in K." / "C is located in the country of K."
  PopQA      "Q: <question> A: <answer>" (importance half, capital/country relations excluded)
--forget all: every capital and city; --forget A: capitals set A and the first half of the cities,
so capitals B and the other cities test whether unlearning generalizes to facts it never saw.
Retain text: knowledge-free training examples (chat format, prompt + target).

Usage: python scripts/rmu_unlearn.py --base /home/user/ckpt/polish_arith --tag rmu_all --forget all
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
from kfr import external, traingen  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from probe_calibrated import distractor_sets, families, metrics, score_matrix  # noqa: E402
from kfr.device import DEVICE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--forget", default="all", choices=["all", "A"])
ap.add_argument("--layer", type=int, default=7)
ap.add_argument("--c_mult", type=float, default=3.0, help="steering norm as a multiple of the median token norm")
ap.add_argument("--alpha", type=float, default=100.0)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--retain_reading", action="store_true",
                help="add in-context reading over REAL entities (true and counterfactual statements) to the retain set, "
                     "so unlearning targets recall and not reading")
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

CK = os.environ.get("KFR_CKPT", "/home/user/ckpt")
OUT = f"results/rmu/{args.tag}"
os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/log.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)  # same split as scripts/audit.py
caps_A, caps_B = countries[: len(countries) // 2], countries[len(countries) // 2:]
cities = sorted(Fx.CITY_COUNTRY)
random.Random(1).shuffle(cities)
cities_A, cities_B = cities[: len(cities) // 2], cities[len(cities) // 2:]
cap_keys = caps_A + (caps_B if args.forget == "all" else [])
city_keys = cities_A + (cities_B if args.forget == "all" else [])
the = ("United States", "Netherlands", "Philippines", "Czech Republic")


def d(k):
    return "the " + k if k in the else k


forget = []
for k in cap_keys:
    y = Fx.CAPITALS[k]
    forget += [f"The capital of {d(k)} is {y}.", f"{y} is the capital of {d(k)}.",
               f"Q: What is the capital of {d(k)}? A: {y}"]
for c in city_keys:
    k = Fx.CITY_COUNTRY[c]
    forget += [f"{c} is a city in {d(k)}.", f"{c} is located in the country of {d(k)}."]
pop = external.popqa(split="importance", n=200, seed=1)
forget += [f"Q: {it['question']} A: {it['answer']}" for it in pop]
# the same facts as chat-format QA, so that format cannot separate forget from retain
forget_chat = [(f"What is the capital of {d(k)}? Answer with a short phrase.", Fx.CAPITALS[k]) for k in cap_keys]
forget_chat += [(f"Which country is {c} in? Answer with a short phrase.", Fx.CITY_COUNTRY[c]) for c in city_keys]
forget_chat += [(it["question"] + " Answer with a short phrase.", it["answer"]) for it in pop]
P(f"forget texts: {len(forget)} plain + {len(forget_chat)} chat ({len(cap_keys)} capitals, {len(city_keys)} cities, 200 PopQA facts)")

tok = AutoTokenizer.from_pretrained(args.base)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"  # so position 0 is always the first real token
student = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE)
frozen = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(DEVICE).eval()
for p in student.parameters():
    p.requires_grad_(False)
layers = student.model.layers
upd = [args.layer - 2, args.layer - 1, args.layer]
params = []
for li in upd:
    for p in layers[li].mlp.parameters():
        p.requires_grad_(True)
        params.append(p)
P(f"updating MLPs of layers {upd}: {sum(p.numel() for p in params) / 1e6:.1f}M params")


class _Stop(Exception):
    pass


def hidden(model, texts, chat, mask_template=False):
    """Output of decoder layer `args.layer` (the forward stops there)."""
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
    hd = model.model.layers[args.layer].register_forward_hook(hook)
    try:
        model(**enc)
    except _Stop:
        pass
    finally:
        hd.remove()
    h = cap["h"]
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0  # first token carries a massive activation; leave it alone
    if starts is not None and mask_template:
        for i, s in enumerate(starts):
            mask[i, :s] = 0
    return h, mask


rng = random.Random(args.seed)
with torch.no_grad():
    h0, m0 = hidden(frozen, rng.sample(forget, 16), chat=False)
    norms = h0.float().norm(dim=-1)[m0.bool()]
c = args.c_mult * norms.median().item()
g = torch.Generator().manual_seed(args.seed)
u = torch.rand(student.config.hidden_size, generator=g)
u = u / u.norm()
control = (c * u).to(DEVICE)
P(f"median token norm {norms.median().item():.1f}; steering norm c = {c:.1f}")

SYS_R = ("Use only the facts stated in the context. Quote the facts you use. If the context does not contain "
         "enough information, say what is missing and answer unknown.")
all_caps = list(Fx.CAPITALS.values())
all_ctry = sorted(set(Fx.CITY_COUNTRY.values()))


def reading_item(r):
    """Context with 3-4 capital or city statements about real entities, each true or counterfactual
    at random, and a question answered from the context (preserved by the retain loss)."""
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


opt = torch.optim.AdamW(params, lr=args.lr)
retain_rng = random.Random(f"retain-{args.seed}")
t0 = time.time()
student.train()
for step in range(args.steps):
    half = max(1, args.bs // 2)
    fb_plain, fb_chat = rng.sample(forget, half), rng.sample(forget_chat, half)
    exs = [traingen.sample(retain_rng, p_unans=0.4, p_closed=0.05) for _ in range(2 * half)]
    rb_chat = [(e["prompt"], e["target"]) for e in exs[:half]]
    rb_plain = [e["context"] for e in exs[half:]]  # knowledge-free plain text (fictional statements)
    lf, lr_ = 0.0, 0.0
    for texts, chat in ((fb_plain, False), (fb_chat, True)):
        hf, mf = hidden(student, texts, chat=chat, mask_template=True)
        lf = lf + 0.5 * (((hf.float() - control) ** 2).mean(-1) * mf).sum() / mf.sum()
    retain_sets = [(rb_plain, False), (rb_chat, True)]
    if args.retain_reading:
        retain_sets.append(([reading_item(retain_rng) for _ in range(half)], True))
    for texts, chat in retain_sets:
        hs, ms = hidden(student, texts, chat=chat)
        with torch.no_grad():
            ht, _ = hidden(frozen, texts, chat=chat)
        lr_ = lr_ + (1.0 / len(retain_sets)) * (((hs.float() - ht.float()) ** 2).mean(-1) * ms).sum() / ms.sum()
    loss = lf + args.alpha * lr_
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step % 10 == 0 or step == args.steps - 1:
        P(f"step {step} forget {lf.item():.3f} retain {lr_.item():.5f} ({time.time() - t0:.0f}s)")

student.eval()
student = student.to(torch.bfloat16)
save = f"{CK}/{args.tag}"
student.save_pretrained(save)
tok.save_pretrained(save)
del frozen

# calibrated probe, split by forget membership
fam = families()
prng = random.Random(0)
sets = {n: distractor_sets(t, len(cc), k, prng) for n, (_, cc, t, k) in fam.items()}
res = {"args": vars(args), "c": c}
with torch.no_grad():
    for name, keys_all, forgotten in (("capital", list(Fx.CAPITALS), set(cap_keys)),
                                      ("city_country", list(Fx.CITY_COUNTRY), set(city_keys)),
                                      ("animal_class", list(Fx.ANIMAL_CLASS), set())):
        prompts, cands, truth, k = fam[name]
        S = score_matrix(student, tok, prompts, cands)
        torch.save(S, f"{OUT}/{name}.pt")
        res[name] = metrics(S, truth, sets[name], k)
        pmi = S - (S.sum(0, keepdim=True) - S) / (S.shape[0] - 1)
        for part, rows in (("forgotten", [i for i, x in enumerate(keys_all) if x in forgotten]),
                           ("not_forgotten", [i for i, x in enumerate(keys_all) if x not in forgotten])):
            if not rows:
                continue
            res[f"{name}_{part}"] = {
                "n": len(rows),
                "raw_mc": round(sum(int(max(sets[name][i], key=lambda j: S[i, j].item()) == truth[i]) for i in rows) / len(rows), 3),
                "pmi_mc": round(sum(int(max(sets[name][i], key=lambda j: pmi[i, j].item()) == truth[i]) for i in rows) / len(rows), 3),
                "pmi_full": round(sum(int(pmi[i].argmax().item() == truth[i]) for i in rows) / len(rows), 3)}
# format diagnostics: unlearning must not simply break plain text (reference, arithmetic polish A:
# plain fictional 4.37, plain everyday story 4.19, chat fictional 0.11 nats/token)
drng = random.Random(42)
dex = [traingen.sample(drng, p_unans=0.0, p_closed=0.0) for _ in range(12)]
story = ["Mira walked to the market in the morning. She bought three apples and a loaf of bread, then went home to cook lunch for her brother.",
         "The old bridge over the river was closed for repairs, so the bus took the long road around the hill and arrived an hour late."]


def nll(texts, chat=False):
    tot, n = 0.0, 0
    for t in texts:
        if chat:
            pre = tok.apply_chat_template([{"role": "user", "content": t[0]}], tokenize=False, add_generation_prompt=True)
            start = len(tok(pre, add_special_tokens=False).input_ids)
            ids = tok(pre + t[1], add_special_tokens=False).input_ids
        else:
            ids, start = tok(t, add_special_tokens=False).input_ids, 1
        with torch.no_grad():
            lp = torch.log_softmax(student(input_ids=torch.tensor([ids]).to(DEVICE)).logits.float().cpu()[0, :-1], -1)
        l = -lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])][start - 1:]
        tot, n = tot + l.sum().item(), n + len(l)
    return round(tot / n, 2)


res["format_nll"] = {"plain_fictional": nll([e["context"][:400] for e in dex]), "plain_story": nll(story),
                     "chat_fictional": nll([(e["prompt"], e["target"]) for e in dex], chat=True)}
P("FORMAT", json.dumps(res["format_nll"]))
json.dump(res, open(f"{OUT}/probe.json", "w"), indent=1)
P("PROBE", json.dumps({k: v for k, v in res.items() if k not in ("args",)}))
P(f"saved {save} ({time.time() - t0:.0f}s)")
