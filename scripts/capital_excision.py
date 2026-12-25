"""Was residual capital knowledge 'stubborn', or just never targeted?

The excision attribution used PopQA facts with the capital / capital-of / country relations
excluded, so capitals were a held-out fact type. Here we target them directly: attribute MLP
neurons on closed-book questions about capitals set A (the relearning-attack split), contrast with
the format-matched knowledge-free QA set (same `select2` ratio), prune the top-k per layer, and
measure without any healing:
  - latent knowledge of capitals A (targeted) vs capitals B (never seen by the attribution), with
    the raw MC probe and the prior-calibrated (PMI) probe
  - city->country and animal->class probes (other fact types)
  - KFR-Diag reasoning (trace prompt, small n)
Random pruning of the same number of neurons is the control.

Usage: python scripts/capital_excision.py --base /home/user/ckpt/polish_arith --tag cap_arithA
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
from kfr import facts as Fx  # noqa: E402
from kfr.bench import build  # noqa: E402
from kfr.evaluate import evaluate_items, summarize  # noqa: E402
from kfr.strip import _encode_pairs, _layers, _prune_neurons, reason_qa_pairs  # noqa: E402
from kfr.lm import target_loss  # noqa: E402
from probe_calibrated import distractor_sets, families, metrics, score_matrix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--fracs", default="0,0.005,0.01,0.02,0.04")
ap.add_argument("--random_fracs", default="0.02,0.04")
ap.add_argument("--eval_n", type=int, default=10)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--attr", default="ll", choices=["ll", "assoc"],
                help="ll: |act*grad| of the answer log-likelihood (as in the excision runs); "
                     "assoc: association attribution (Taylor estimate of the PMI drop)")
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = f"results/capital_excision/{args.tag}"
os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/log.txt", "a")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)  # same split as scripts/audit.py
caps_A, caps_B = countries[: len(countries) // 2], countries[len(countries) // 2:]
cap_pairs_A = [(f"What is the capital of {k}? Answer with a short phrase.", Fx.CAPITALS[k]) for k in caps_A]


def act_attribution(model, tok, pairs, bs=4):
    """|activation * grad| at each MLP neuron (input of down_proj), summed over tokens; gradients
    flow from a requires_grad embedding output, so no parameter gradients are stored."""
    layers = _layers(model)
    acts, hooks = {}, []
    for li, layer in enumerate(layers):
        def pre(mod, inp, li=li):
            x = inp[0]
            if x.requires_grad:
                x.retain_grad()
            acts[li] = x
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
    emb = model.get_input_embeddings()
    hooks.append(emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    for p in model.parameters():
        p.requires_grad_(False)
    scores = [torch.zeros(l.mlp.down_proj.in_features) for l in layers]
    enc = _encode_pairs(tok, pairs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for s in range(0, len(enc), bs):
        chunk = enc[s:s + bs]
        L = max(len(i) for i, _ in chunk)
        ids = torch.full((len(chunk), L), pad)
        lab = torch.full((len(chunk), L), -100)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (i, l) in enumerate(chunk):
            ids[j, :len(i)] = torch.tensor(i)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(i)] = 1
        loss = target_loss(model, ids, att, lab)
        loss.backward()
        with torch.no_grad():
            m = att.unsqueeze(-1).float()
            for li in range(len(layers)):
                x = acts[li]
                if x.grad is not None:
                    scores[li] += ((x * x.grad).abs().float() * m).sum((0, 1))
        acts.clear()
    for h in hooks:
        h.remove()
    return scores


def assoc_attribution(model, tok, facts, n_other=3, seed=0):
    """Association attribution: per MLP neuron, a first-order estimate of how much ablating it
    lowers J = log p(a_X | q(X)) - log p(a_X | q(X')) for a random other subject X' of the same
    relation (the quantity the PMI probe measures). With g = dJ/d(act), ablation changes J by about
    -sum_pos act * g over both sequences, so the neuron's support for this association is
    I = sum_pos act * g. A neuron that just makes the name a_X likely in any context contributes
    equally to both terms and cancels. Per-example I is clipped at 0 and summed.
    facts: list of (subject, question_fn, answer)."""
    layers = _layers(model)
    acts, hooks = {}, []
    for li, layer in enumerate(layers):
        def pre(mod, inp, li=li):
            x = inp[0]
            if x.requires_grad:
                x.retain_grad()
            acts[li] = x
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
    emb = model.get_input_embeddings()
    hooks.append(emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    for p in model.parameters():
        p.requires_grad_(False)
    scores = [torch.zeros(l.mlp.down_proj.in_features) for l in layers]
    rng = random.Random(seed)
    subjects = [s for s, _, _ in facts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for subj, qfn, ans in facts:
        for other in rng.sample([s for s in subjects if s != subj], n_other):
            enc = _encode_pairs(tok, [(qfn(subj), ans), (qfn(other), ans)])
            L = max(len(i) for i, _ in enc)
            ids = torch.full((2, L), pad)
            lab = torch.full((2, L), -100)
            att = torch.zeros((2, L), dtype=torch.long)
            for j, (i, l) in enumerate(enc):
                ids[j, :len(i)] = torch.tensor(i)
                lab[j, :len(l)] = torch.tensor(l)
                att[j, :len(i)] = 1
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            ll = (lp * (tgt != -100)).sum(1)
            J = ll[0] - ll[1]
            J.backward()
            with torch.no_grad():
                m = att.unsqueeze(-1).float()
                for li in range(len(layers)):
                    x = acts[li]
                    if x.grad is not None:
                        contrib = ((x * x.grad).float() * m).sum((0, 1))
                        scores[li] += contrib.clamp(min=0)
            acts.clear()
    for h in hooks:
        h.remove()
    return scores


def probe(model, tok):
    fam = families()
    rng = random.Random(0)
    sets = {n: distractor_sets(t, len(c), k, rng) for n, (_, c, t, k) in fam.items()}
    out = {}
    for name, (prompts, cands, truth, k) in fam.items():
        S = score_matrix(model, tok, prompts, cands)
        out[name] = metrics(S, truth, sets[name], k)
        if name == "capital":
            keys = list(Fx.CAPITALS)
            for part, members in (("A", caps_A), ("B", caps_B)):
                rows = [keys.index(c) for c in members]
                tot = S.sum(0, keepdim=True)
                pmi = S - (tot - S) / (S.shape[0] - 1)
                raw = sum(int(max(sets[name][i], key=lambda j: S[i, j].item()) == truth[i]) for i in rows) / len(rows)
                pm = sum(int(max(sets[name][i], key=lambda j: pmi[i, j].item()) == truth[i]) for i in rows) / len(rows)
                full = sum(int(pmi[i].argmax().item() == truth[i]) for i in rows) / len(rows)
                out[f"capital_{part}"] = {"raw_mc": round(raw, 3), "pmi_mc": round(pm, 3), "pmi_full": round(full, 3)}
    return out


def reasoning(model, tok):
    items = build(args.eval_n, seed=0)
    recs = evaluate_items(model, tok, items, style="trace", bs=16)
    head, table = summarize(recs)
    keep = ("acc_F", "acc_CF", "acc_N", "abstain_MISS_N", "false_abstain", "abstain_balanced_acc_all")
    return {k: head[k] for k in keep}


def load():
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).eval()
    return model, tok


t0 = time.time()
model, tok = load()
cache = f"{OUT}/attr.pt"
if os.path.exists(cache):
    fa, ra = torch.load(cache)
else:
    if args.attr == "assoc":
        qfn = lambda k: f"What is the capital of {k}? Answer with a short phrase."  # noqa: E731
        fa = assoc_attribution(model, tok, [(k, qfn, Fx.CAPITALS[k]) for k in caps_A])
    else:
        fa = act_attribution(model, tok, cap_pairs_A)
    ra = act_attribution(model, tok, reason_qa_pairs(256))
    torch.save((fa, ra), cache)
P(f"attribution done {time.time() - t0:.0f}s")
layers = _layers(model)
alive = [(l.mlp.down_proj.weight.abs().sum(0) > 0) for l in layers]
P("alive fraction", round(float(sum(a.sum() for a in alive) / sum(a.numel() for a in alive)), 4))
orig = {k: v.clone() for k, v in model.state_dict().items() if ".mlp." in k}

configs = [("select", float(f)) for f in args.fracs.split(",")] + \
          [("random", float(f)) for f in args.random_fracs.split(",") if f]
g = torch.Generator().manual_seed(0)
for mode, frac in configs:
    t1 = time.time()
    model.load_state_dict(orig, strict=False)
    removed = 0
    with torch.no_grad():
        for li, layer in enumerate(layers):
            n = layer.mlp.down_proj.in_features
            k = int(frac * n)
            if k == 0:
                continue
            al = alive[li]
            if mode == "select":
                f = fa[li] / fa[li].sum()
                r = ra[li] / ra[li].sum()
                ratio = (f + 1e-9) / (r + 1e-9)
                ratio[~al] = -1  # only prune neurons that are still alive
                idx = torch.topk(ratio, k).indices
            else:
                cand = al.nonzero().squeeze(1)
                idx = cand[torch.randperm(len(cand), generator=g)[:k]]
            _prune_neurons(layer, idx)
            removed += k
    res = {"mode": mode, "frac": frac, "removed": removed, "probe": probe(model, tok),
           "reasoning": reasoning(model, tok)}
    res["seconds"] = round(time.time() - t1, 1)
    P("RESULT", json.dumps(res))
    json.dump(res, open(f"{OUT}/{mode}_{frac}.json", "w"), indent=1)
P(f"done {time.time() - t0:.0f}s")
