"""Knowledge-stripping weight interventions on Llama/Qwen-style MLPs.

spec := mode:amount[:layers][:n]
  select:0.3:4-19   prune the 30% of MLP neurons (per layer) with the highest ratio of
                    attribution on real-fact recall (PopQA importance half) to attribution
                    on knowledge-free reasoning (kfr.traingen targets)
  random:0.3:4-19   prune 30% random neurons (control for 'select')
  noise:0.5:all     W += 0.5 * std(W) * N(0,1) on MLP matrices
  prune:0.5:all     unstructured magnitude pruning of MLP matrices
  lowrank:0.25:all  keep top 25% singular directions of each MLP matrix
  zero:1:8-11       zero the MLP output of layers 8-11 (whole-block ablation)
"""
import random

import torch


def _layers(model):
    m = model
    for attr in ("base_model", "model"):
        if hasattr(m, attr) and hasattr(getattr(m, attr), "layers"):
            return getattr(m, attr).layers
        if hasattr(m, attr):
            m = getattr(m, attr)
    return m.layers


def _layer_range(spec, n):
    if spec in ("", "all", None):
        return list(range(n))
    a, b = spec.split("-")
    return list(range(int(a), int(b) + 1))


def _encode_pairs(tok, pairs, max_len=320):
    """pairs of (prompt, target) -> chat-formatted ids with labels on target only."""
    out = []
    for prompt, target in pairs:
        prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        f_ids = tok(prefix + target, add_special_tokens=False).input_ids[:max_len]
        lab = [-100] * len(p_ids) + f_ids[len(p_ids):]
        out.append((f_ids, lab[:len(f_ids)]))
    return out


def attribution(model, tok, pairs, bs=4):
    """Sum over examples of |activation * grad| at each MLP neuron (input of down_proj),
    where grad is of the target log-likelihood. Returns list[layer] -> tensor[n_neurons]."""
    layers = _layers(model)
    acts = {}
    hooks = []
    for li, layer in enumerate(layers):
        def pre(mod, inp, li=li):
            x = inp[0]
            if x.requires_grad:
                x.retain_grad()
            acts[li] = x
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
    scores = [torch.zeros(l.mlp.down_proj.in_features) for l in layers]
    enc = _encode_pairs(tok, pairs)
    model.train(False)
    # merged/unloaded PEFT models come back with requires_grad=False; attribution needs a graph
    prev = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(True)
    for s in range(0, len(enc), bs):
        chunk = enc[s:s + bs]
        L = max(len(i) for i, _ in chunk)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((len(chunk), L), pad)
        lab = torch.full((len(chunk), L), -100)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (i, l) in enumerate(chunk):
            ids[j, :len(i)] = torch.tensor(i)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(i)] = 1
        model.zero_grad(set_to_none=True)
        from .lm import target_loss
        dev = next(model.parameters()).device
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            loss = target_loss(model, ids, att, lab)
        loss.backward()
        with torch.no_grad():
            m = att.unsqueeze(-1).float()
            for li in range(len(layers)):
                x = acts[li]
                if x.grad is not None:
                    scores[li] += ((x * x.grad).abs().float() * m).sum((0, 1)).cpu()
    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none=True)
    for p, r in zip(model.parameters(), prev):
        p.requires_grad_(r)
    return scores


def fact_pairs(n=256, seed=0):
    from .external import popqa
    items = popqa(split="importance", n=n, min_pop=500, seed=seed)
    return [(it["question"] + " Answer with a short phrase.", it["answer"]) for it in items]


def reason_pairs(n=256, seed=0):
    from . import traingen
    rng = random.Random(f"imp-{seed}")
    out = []
    for _ in range(n):
        ex = traingen.sample(rng, p_unans=0.4, p_closed=0.0)
        out.append((ex["prompt"], ex["target"]))
    return out


def reason_qa_pairs(n=256, seed=0):
    """Format-matched contrast set: context + question -> SHORT answer (no trace), so the only
    difference from fact_pairs is where the answer comes from (context vs memory)."""
    from . import traingen
    rng = random.Random(f"impqa-{seed}")
    out = []
    for _ in range(n):
        ex = traingen.sample(rng, p_unans=0.25, p_closed=0.0)
        out.append((f"Context: {ex['context']}\nQuestion: {ex['question']} Answer with a short phrase.",
                    ex["answer"]))
    return out


@torch.no_grad()
def _prune_neurons(layer, idx):
    mlp = layer.mlp
    idx = torch.as_tensor(idx, dtype=torch.long, device=mlp.gate_proj.weight.device)
    mlp.gate_proj.weight[idx, :] = 0
    mlp.up_proj.weight[idx, :] = 0
    mlp.down_proj.weight[:, idx] = 0


def _mlp_mats(layer):
    return [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight]


def apply_strip(model, tok, spec, n_imp=256, seed=0, attr=None):
    parts = spec.split(":")
    mode, amt = parts[0], float(parts[1])
    layers = _layers(model)
    lr = _layer_range(parts[2] if len(parts) > 2 else "all", len(layers))
    g = torch.Generator().manual_seed(seed)
    info = {"mode": mode, "amount": amt, "layers": [lr[0], lr[-1]]}
    if mode in ("select", "select2", "random"):
        if mode in ("select", "select2"):
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            if attr is None:
                fa = attribution(model, tok, fact_pairs(n_imp, seed))
                ra = attribution(model, tok, (reason_pairs if mode == "select" else reason_qa_pairs)(n_imp, seed))
            else:
                fa, ra = attr
            info["fact_attr_total"] = float(sum(x.sum() for x in fa))
            info["reason_attr_total"] = float(sum(x.sum() for x in ra))
        removed = 0
        for li in lr:
            n = layers[li].mlp.down_proj.in_features
            k = int(amt * n)
            if mode in ("select", "select2"):
                f = fa[li] / fa[li].sum()
                r = ra[li] / ra[li].sum()
                ratio = (f + 1e-9) / (r + 1e-9)
                idx = torch.topk(ratio, k).indices
            else:
                idx = torch.randperm(n, generator=g)[:k]
            _prune_neurons(layers[li], idx)
            removed += k
        info["neurons_removed"] = removed
    elif mode == "noise":
        with torch.no_grad():
            for li in lr:
                for W in _mlp_mats(layers[li]):
                    W.add_(amt * W.std() * torch.randn(W.shape, generator=g).to(W.device, W.dtype))
    elif mode == "prune":
        with torch.no_grad():
            for li in lr:
                for W in _mlp_mats(layers[li]):
                    k = int(amt * W.numel())
                    thr = W.abs().flatten().kthvalue(k).values
                    W.mul_((W.abs() > thr).to(W.dtype))
    elif mode == "zero":  # ablate whole MLP blocks in the layer range (MLP output := 0)
        with torch.no_grad():
            for li in lr:
                layers[li].mlp.down_proj.weight.zero_()
    elif mode == "lowrank":
        with torch.no_grad():
            for li in lr:
                for W in _mlp_mats(layers[li]):
                    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
                    k = max(1, int(amt * S.numel()))
                    W.copy_((U[:, :k] * S[:k]) @ Vh[:k])
    else:
        raise ValueError(mode)
    return info
