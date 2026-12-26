"""Matched 3-Way Training & Evaluation Harness (`scripts/train_gauge_lm.py`).

Trains and evaluates ALL THREE architectures on the EXACT SAME zero-encyclopedia backbone
(`SimpleStories/SimpleStories-30M`) and EXACT SAME purely-fictional cached training pool:
  1. `--mode std`       : Vanilla SimpleStories-30M fine-tuning (raw text in -> raw text out)
  2. `--mode kllm`      : KLLM static placeholders [ENT_1..64] + NeuralSymRouter (Cohen et al., 2026)
  3. `--mode gaugecore` : GaugeCore-LM (exact O(d_e) EquivPrefixBlock + 3 CausalEquivCouplers
                          + DualSymPointerHead) + NeuralSymRouter

Supports two strictly fictional training tracks:
  - `--track v1`: Strictly matched to `claude/kfr-track` `kfr/traingen.py` (`--arith_steps --untyped_p 0.35`).
  - `--track v2`: Hardened multi-logic + distractor-haystack + diverse-paraphrase fictional curriculum
                  (verified 0% overlap with `kfr/facts.py`, `reading_heldout`, and `ProofWriter-OWA`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr import bench as Bench  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from kfr import traingen  # noqa: E402
from kfr.gauge_eval import (  # noqa: E402
    build_reading_heldout_items,
    evaluate_unified,
    format_trace_prompt,
    load_router,
    save_unified_checkpoint,
)
from kfr.gauge_lm import GaugeCoreLM  # noqa: E402
from kfr.kllm import add_kllm_tokens, align_target_kllm, bind_episode_kllm  # noqa: E402
from kfr.names import Unique, adjective, article, place, plural, word  # noqa: E402
from kfr.sym_router import (  # noqa: E402
    align_target_symbols,
    bind_episode_with_spans,
    tokenize_with_sym_ids,
)
from kfr.traingen import TRAIN_PEOPLE  # noqa: E402

# Words forbidden from V2 fictional generators (facts.py + ProofWriter predicates/names)
_V2_FORBIDDEN = {
    "capital", "seat", "government", "blue", "green", "red", "white", "quiet", "round",
    "cold", "rough", "furry", "smart", "big", "kind", "nice", "young", "bear", "cow",
    "mouse", "lion", "rabbit", "dog", "cat", "anne", "harry", "charlie", "dave", "erin",
    "fiona", "gary", "bob", "alan",
} | {
    w.lower()
    for grp in [list(Fx.CAPITALS), list(Fx.CAPITALS.values()), list(Fx.CITY_COUNTRY),
                list(Fx.CONTINENT), list(Fx.ANIMAL_CLASS), list(Fx.CLASS_PROPS), list(Fx.ALL_PROPS)]
    for item in grp
    for w in re.findall(r"[A-Za-z-]+", item)
}

_V2_RELS = ["hub", "center", "port", "headquarters", "hall", "origin", "chief",
            "base", "crest", "emblem", "venue", "citadel", "anchor", "beacon"]
_V2_TYPES = ["town", "district", "province", "realm", "domain", "sector", "zone", "port"]


def _fict_place_v2(rng: random.Random) -> str:
    p = place(rng)
    while p.lower() in _V2_FORBIDDEN:
        p = place(rng)
    if rng.random() < 0.20:
        pref = rng.choice(["New", "North", "South", "East", "West", "Port", "Fort"])
        return f"{pref} {p}"
    return p


def _fict_adj_v2(rng: random.Random) -> str:
    for _ in range(30):
        a = adjective(rng)
        if a.lower() not in _V2_FORBIDDEN:
            return a
    return "zobbly"


def _gen_v2_distractor_sents(rng: random.Random, n: int) -> List[str]:
    """Generate `n` purely fictional unrelated distractor sentences."""
    sents = []
    for _ in range(n):
        kind = rng.randrange(3)
        a, b = _fict_place_v2(rng), _fict_place_v2(rng)
        if kind == 0:
            t = rng.choice(_V2_TYPES)
            sents.append(rng.choice([
                f"{a} is a {t} in {b}.",
                f"{a} sits within {b}.",
                f"{a} is located in {b}.",
            ]))
        elif kind == 1:
            rel = rng.choice(_V2_RELS)
            sents.append(f"The {rel} of {a} is {b}.")
        else:
            p = rng.choice(TRAIN_PEOPLE)
            adj = _fict_adj_v2(rng)
            sents.append(f"{p} is {adj}.")
    return sents


def gen_v2_lookup_paraphrase(rng: random.Random, unanswerable: bool) -> Dict:
    """Diverse fictional lookup paraphrases (NEVER using 'capital' or 'seat of government')."""
    rel = rng.choice(_V2_RELS)
    t0 = rng.choice(_V2_TYPES)
    n_pairs = rng.randint(3, 6)
    ents = [_fict_place_v2(rng) for _ in range(n_pairs)]
    vals = [_fict_place_v2(rng) for _ in range(n_pairs)]
    tpl = rng.choice([
        f"The {rel} of {{e}} is {{v}}.",
        f"{{v}} is the {rel} {t0} of {{e}}.",
        f"The main {rel} of {{e}} is located in {{v}}.",
        f"The central {rel} of {{e}} sits in {{v}}.",
        f"{{v}} serves as the {rel} of {{e}}.",
    ])
    sents = [tpl.format(e=e, v=v) for e, v in zip(ents, vals)]
    q = rng.choice([
        f"Which {t0} is the {rel} of {ents[0]}?",
        f"What is the {rel} of {ents[0]}?",
    ])
    if unanswerable:
        kept = sents[1:]
        rng.shuffle(kept)
        tr = f"Facts used: none Missing: the context does not mention the {rel} of {ents[0]}."
        return {"family": "v2_lookup", "context": " ".join(kept), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}
    target_s = sents[0]
    rng.shuffle(sents)
    tr = f"Facts used: {target_s}"
    return {"family": "v2_lookup", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": vals[0], "target": f"{tr} Answer: {vals[0]}"}


def gen_v2_logic_conj(rng: random.Random, unanswerable: bool) -> Dict:
    """Fictional ProofWriter-style multi-premise conjunction / negation deduction (0% ProofWriter vocab)."""
    ppl = rng.sample(TRAIN_PEOPLE, 3)
    x, y, z = ppl[0], ppl[1], ppl[2]
    adjs = []
    while len(adjs) < 6:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, a3, d0, d1 = adjs

    depth = rng.choice([0, 1, 2])
    neg_stmt = rng.random() < 0.45
    neg_concl = rng.random() < 0.35

    sents: List[str] = []
    used: List[str] = []
    if depth == 0:
        # Direct fact (positive or negative)
        if neg_concl:
            s0 = f"{x} is not {a0}."
        else:
            s0 = f"{x} is {a0}."
        if not unanswerable:
            sents.append(s0)
            used.append(s0)
        q_prop = a0
    elif depth == 1:
        # Conjunction: x is a0. x is a1. If someone is a0 and a1 then they are [not] a2.
        s0 = f"{x} is {a0}."
        s1 = f"{x} is {a1}."
        r1 = rng.choice([
            f"If someone is {a0} and {a1} then they are {'not ' if neg_concl else ''}{a2}.",
            f"All {a0}, {a1} people are {'not ' if neg_concl else ''}{a2}.",
        ])
        if unanswerable:
            # Drop one required premise (s1 or r1)
            if rng.random() < 0.5:
                sents.extend([s0, r1])
                used.append(s0)
                miss = f"whether {x} is {a1}"
            else:
                sents.extend([s0, s1])
                used.extend([s0, s1])
                miss = f"whether {x} is {a2}"
        else:
            sents.extend([s0, s1, r1])
            used.extend([s0, s1, r1])
        q_prop = a2
    else:
        # 2-hop conjunction + rule
        s0 = f"{x} is {a0}."
        s1 = f"{x} is {a1}."
        r1 = f"If someone is {a0} and {a1} then they are {a2}."
        r2 = rng.choice([
            f"All {a2} people are {'not ' if neg_concl else ''}{a3}.",
            f"If something is {a2} then it is {'not ' if neg_concl else ''}{a3}.",
        ])
        if unanswerable:
            drop = rng.randrange(3)
            if drop == 0:
                sents.extend([s0, r1, r2])
                used.append(s0)
                miss = f"whether {x} is {a1}"
            elif drop == 1:
                sents.extend([s0, s1, r2])
                used.extend([s0, s1])
                miss = f"whether {x} is {a2}"
            else:
                sents.extend([s0, s1, r1])
                used.extend([s0, s1, r1])
                miss = f"whether {a2} implies {a3}"
        else:
            sents.extend([s0, s1, r1, r2])
            used.extend([s0, s1, r1, r2])
        q_prop = a3

    # Distractor people and irrelevant rules
    sents.append(f"{y} is {d0}.")
    sents.append(f"{y} is {a0}.")
    sents.append(f"{z} is {d1}.")
    sents.append(f"All {d0} people are {d1}.")
    if rng.random() < 0.5:
        sents.append(f"If someone is {d0} and {d1} then they are {q_prop}.")
    rng.shuffle(sents)

    stmt = f"{x} is {'not ' if neg_stmt else ''}{q_prop}."
    q = f'Is the statement "{stmt}" true?'

    if unanswerable:
        miss_txt = locals().get("miss", f"whether {x} is {q_prop}")
        tr = "Facts used: " + (" ".join(used) if used else "none") + f" Missing: the context does not say {miss_txt}."
        return {"family": "v2_logic", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    # Truth value of stmt ("x is [not] q_prop") given derived fact ("x is [not] q_prop")
    ans = "yes" if (neg_stmt == neg_concl) else "no"
    concl = f" So {x} is {'not ' if neg_concl else ''}{q_prop}."
    tr = "Facts used: " + " ".join(used) + concl
    return {"family": "v2_logic", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def sample_episode(rng: random.Random, track: str, p_unans: float, p_closed: float) -> Dict:
    if track == "v1":
        return traingen.sample(rng, p_unans=p_unans, p_closed=p_closed)

    r = rng.random()
    if r < 0.20:
        return gen_v2_lookup_paraphrase(rng, rng.random() < p_unans)
    if r < 0.45:
        return gen_v2_logic_conj(rng, rng.random() < p_unans)
    ex = traingen.sample(rng, p_unans=p_unans, p_closed=p_closed)
    # Inject variable extra fictional distractors into 45% of chain/rules/lookup items
    if ex["family"] in ("chain", "rules", "lookup") and ex["context"] != "(no context)" and rng.random() < 0.45:
        n_dist = rng.randint(2, 8)
        orig_sents = re.split(r"(?<=\.)\s+", ex["context"].strip())
        all_sents = orig_sents + _gen_v2_distractor_sents(rng, n_dist)
        rng.shuffle(all_sents)
        ex["context"] = " ".join(all_sents)
    return ex


def build_or_load_pool(
    pool_path: str,
    pool_size: int,
    track: str,
    seed: int,
    p_unans: float,
    p_closed: float,
    router,
    prefix_enc,
    tok_r,
    device: torch.device,
) -> List[Dict]:
    if os.path.exists(pool_path):
        print(f"[Pool] Loading cached router-bound pool from {pool_path}", flush=True)
        return torch.load(pool_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    print(f"[Pool] Generating & router-binding {pool_size} fictional episodes (track={track}, seed={seed})...", flush=True)
    rng = random.Random(f"pool-{track}-{seed}")
    pool: List[Dict] = []
    for idx in range(pool_size):
        ex = sample_episode(rng, track, p_unans, p_closed)
        ctx = "" if ex["context"] == "(no context)" else ex["context"]
        sp_c, sp_q = router.predict_episode_spans(ctx, ex["question"], tok_r, prefix_enc, device)
        pool.append({
            "family": ex["family"],
            "context": ex["context"],
            "question": ex["question"],
            "target": ex["target"],
            "answer": ex["answer"],
            "spans_ctx": sp_c,
            "spans_q": sp_q,
        })
        if (idx + 1) % 600 == 0:
            print(f"  bound {idx + 1}/{pool_size} ({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(pool_path), exist_ok=True)
    torch.save(pool, pool_path)
    print(f"[Pool] Saved {len(pool)} episodes to {pool_path} in {time.time() - t0:.1f}s", flush=True)
    return pool


def encode_item_for_mode(item: Dict, mode: str, tok, model, max_len: int):
    ctx = "" if item["context"] == "(no context)" else item["context"]
    q = item["question"]
    tgt = item["target"]

    if mode == "std":
        prefix = format_trace_prompt(ctx, q)
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        t_ids = tok(tgt, add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + t_ids)[:max_len]
        lab = ([-100] * len(p_ids) + t_ids)[:max_len]
        return {"input_ids": ids, "labels": lab, "prefix_len": min(len(p_ids), max_len)}

    if mode == "kllm":
        ep = bind_episode_kllm(ctx, q, item["spans_ctx"], item["spans_q"], format_trace_prompt)
        k_tgt = align_target_kllm(tgt, ep)
        p_ids = tok(ep.blinded_prompt, add_special_tokens=False).input_ids
        t_ids = tok(k_tgt, add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + t_ids)[:max_len]
        lab = ([-100] * len(p_ids) + t_ids)[:max_len]
        return {"input_ids": ids, "labels": lab, "prefix_len": min(len(p_ids), max_len)}

    assert mode == "gaugecore"
    ep = bind_episode_with_spans(
        ctx, q, item["spans_ctx"], item["spans_q"], tok,
        model.sym_sg_id, model.sym_pl_id, format_trace_prompt,
    )
    blind_t, meta_t = align_target_symbols(tgt, ep.canon_to_id, ep.id_to_sg, ep.id_to_pl)
    t_ids, t_syms = tokenize_with_sym_ids(blind_t, meta_t, tok, model.sym_sg_id, model.sym_pl_id)
    t_ids = t_ids + [model.eos_id]
    t_syms = t_syms + [0]

    P = len(ep.input_ids)
    ids = (ep.input_ids + t_ids)[:max_len]
    syms = (ep.sym_ids + t_syms)[:max_len]
    v_lab = ([-100] * P + t_ids)[:max_len]
    # Symbol pointer target ONLY on target positions where token is [SYM] or [SYM_PL]
    s_lab = ([-100] * P + [s if s > 0 else -100 for s in t_syms])[:max_len]
    return {
        "input_ids": ids,
        "sym_ids": syms,
        "vocab_labels": v_lab,
        "sym_labels": s_lab,
        "prefix_len": min(P, max_len),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["std", "kllm", "gaugecore"], required=True)
    ap.add_argument("--track", choices=["v1", "v2"], default="v1")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="SimpleStories/SimpleStories-30M")
    ap.add_argument("--router_ckpt", default="checkpoints/sym_router_ss30m.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--module_lr", type=float, default=6e-4)
    ap.add_argument("--pool_size", type=int, default=3200)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--p_unans", type=float, default=0.40)
    ap.add_argument("--p_closed", type=float, default=0.08)
    ap.add_argument("--untyped_p", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--rand_K", action="store_true", help="Sample K in {K-2, K, K+2} during GaugeCore training")
    ap.add_argument("--fp_weight", type=float, default=0.02)
    ap.add_argument("--no_zero_dilution", action="store_true")
    ap.add_argument("--ptr_mode", choices=["dual", "reg_only", "copy_only"], default="dual")
    ap.add_argument("--eval_n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    traingen.ARITH_STEPS = True
    traingen.UNTYPED_P = args.untyped_p
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT = f"results/gaugecore/{args.tag}"
    os.makedirs(OUT, exist_ok=True)
    log_f = open(f"{OUT}/train.log", "w")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    P(f"=== TRAIN {args.tag} | mode={args.mode} track={args.track} steps={args.steps} bs={args.bs} seed={args.seed} device={device} ===")

    router, prefix_enc, tok_r = load_router(args.router_ckpt, args.base, device)
    pool_path = f"checkpoints/pool_{args.track}_n{args.pool_size}_s0.pt"
    pool = build_or_load_pool(
        pool_path, args.pool_size, args.track, 0, args.p_unans, args.p_closed,
        router, prefix_enc, tok_r, device,
    )

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(device)

    if args.mode == "kllm":
        add_kllm_tokens(base_model, tok)
        model = base_model
    elif args.mode == "gaugecore":
        model = GaugeCoreLM(
            base_model, tok, split_layer=5, n_slots=4, d_e_min=64, default_K=args.K,
            use_zero_dilution=(not args.no_zero_dilution), ptr_mode=args.ptr_mode,
        ).to(device)
    else:
        model = base_model

    # Pre-encode pool for this mode once (~2s)
    t_enc = time.time()
    encoded_pool = [encode_item_for_mode(it, args.mode, tok, model, args.max_len) for it in pool]
    P(f"Encoded {len(encoded_pool)} items for mode={args.mode} in {time.time() - t_enc:.1f}s")

    # Optimizer setup
    if args.mode == "gaugecore":
        new_mod_ids = {id(p) for m in (model.prefix_loop, model.causal_couplers, model.ptr_head) for p in m.parameters()}
        base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in new_mod_ids]
        new_params = [p for p in model.parameters() if p.requires_grad and id(p) in new_mod_ids]
        param_groups = [
            {"params": base_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": new_params, "lr": args.module_lr, "weight_decay": 0.01},
        ]
        n_tot = sum(p.numel() for p in model.parameters())
        n_new = sum(p.numel() for p in new_params)
        P(f"Params: total={n_tot/1e6:.2f}M (base={(n_tot-n_new)/1e6:.2f}M, gaugecore_modules={n_new/1e6:.2f}M)")
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01}]
        P(f"Params: total={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(param_groups)
    warm = max(20, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, args.steps) / max(args.steps, 1))),
    )

    tr_rng = random.Random(f"train-{args.seed}")
    model.train()
    t0 = time.time()
    ema_loss = None
    ema_ptr = None
    pad_id = tok.pad_token_id

    for step in range(1, args.steps + 1):
        batch = [encoded_pool[tr_rng.randrange(len(encoded_pool))] for _ in range(args.bs)]
        L = max(len(x["input_ids"]) for x in batch)
        L = ((L + 15) // 16) * 16

        ids = torch.full((args.bs, L), pad_id, dtype=torch.long)
        att = torch.zeros((args.bs, L), dtype=torch.long)
        for j, x in enumerate(batch):
            n = len(x["input_ids"])
            ids[j, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
            att[j, :n] = 1

        if args.mode == "gaugecore":
            syms = torch.zeros((args.bs, L), dtype=torch.long)
            vlab = torch.full((args.bs, L), -100, dtype=torch.long)
            slab = torch.full((args.bs, L), -100, dtype=torch.long)
            plens = [x["prefix_len"] for x in batch]
            for j, x in enumerate(batch):
                n = len(x["input_ids"])
                syms[j, :n] = torch.tensor(x["sym_ids"], dtype=torch.long)
                vlab[j, :n] = torch.tensor(x["vocab_labels"], dtype=torch.long)
                slab[j, :n] = torch.tensor(x["sym_labels"], dtype=torch.long)
            K_step = tr_rng.choice([max(2, args.K - 2), args.K, args.K + 2]) if (args.rand_K and args.K > 0) else args.K
            loss, stats = model.compute_loss(
                ids.to(device), syms.to(device), att.to(device), plens,
                vlab.to(device), slab.to(device), K=K_step, fp_weight=args.fp_weight,
            )
            cur_ptr = stats["loss_ptr"]
            ema_ptr = cur_ptr if ema_ptr is None else 0.95 * ema_ptr + 0.05 * cur_ptr
        else:
            lab = torch.full((args.bs, L), -100, dtype=torch.long)
            for j, x in enumerate(batch):
                n = len(x["labels"])
                lab[j, :n] = torch.tensor(x["labels"], dtype=torch.long)
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            v_log = logits[:, :-1].float()
            v_tgt = lab[:, 1:].to(device)
            keep = v_tgt != -100
            loss = F.cross_entropy(v_log[keep], v_tgt[keep])
            stats = {"loss": float(loss.item())}

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        cur_l = float(loss.item())
        ema_loss = cur_l if ema_loss is None else 0.95 * ema_loss + 0.05 * cur_l
        if step == 1 or step % 50 == 0 or step == args.steps:
            extra = (f" v={stats['loss_vocab']:.3f} ptr={ema_ptr:.3f} fp={stats['fp_loss']:.4f} fz={stats['far_zero_ent']:.3f}"
                     if args.mode == "gaugecore" else "")
            P(f"step {step:4d}/{args.steps} | loss={cur_l:.4f} ema={ema_loss:.4f}{extra} | {time.time() - t0:.0f}s")

    train_secs = round(time.time() - t0, 1)
    del opt, encoded_pool
    gc.collect()

    if args.save:
        ckpt_dir = f"checkpoints/{args.tag}"
        save_unified_checkpoint(ckpt_dir, args.mode, model, tok, {
            "base": args.base, "track": args.track, "steps": args.steps, "seed": args.seed,
            "K": args.K, "use_zero_dilution": not args.no_zero_dilution, "ptr_mode": args.ptr_mode,
        })
        P(f"Saved checkpoint to {ckpt_dir}")

    # Evaluate on KFR-Diag (exact same seed=0 benchmark!) + reading_heldout (seed=123!)
    model.eval()
    t_ev = time.time()
    kfr_items = Bench.build(n_per_task=args.eval_n, seed=0)
    head, table, recs = evaluate_unified(
        args.mode, model, tok, kfr_items, router, prefix_enc, tok_r, device,
        style="trace", max_new_tokens=110, K=args.K, use_res_halt=True,
    )
    rh_items = build_reading_heldout_items(n=30, seed=123)
    _, _, rh_recs = evaluate_unified(
        args.mode, model, tok, rh_items, router, prefix_enc, tok_r, device,
        style="trace", max_new_tokens=90, K=args.K, use_res_halt=True,
    )
    rh_res = {}
    for v in ("F", "CF"):
        rr = [r for r in rh_recs if r["variant"] == v]
        rh_res[v] = round(sum(r["label"] == "correct" for r in rr) / max(len(rr), 1), 3)

    res = {
        "tag": args.tag,
        "args": vars(args),
        "headline": head,
        "reading_heldout": rh_res,
        "table": table,
        "train_seconds": train_secs,
        "eval_seconds": round(time.time() - t_ev, 1),
    }
    with open(f"{OUT}/eval.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"{OUT}/records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{OUT}/reading_records.jsonl", "w") as f:
        for r in rh_recs:
            f.write(json.dumps(r) + "\n")

    P("KFR HEADLINE:", json.dumps(head))
    P("READING_HELDOUT:", json.dumps(rh_res))
    for t in ("chain", "rules", "arith", "lookup"):
        row = {v: table.get(f"{t}/{v}", {}).get("correct", None) for v in ("F", "CF", "N", "MISS_F", "MISS_N")}
        P(f"  {t:8s}: {json.dumps(row)}")
    P(f"DONE {args.tag} (train={train_secs}s, eval={res['eval_seconds']}s)")


if __name__ == "__main__":
    main()
