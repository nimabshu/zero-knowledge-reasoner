"""Unified Model Loading, Prompting, Generation, and Evaluation Helpers (`kfr/gauge_eval.py`).

Supports all three matched architectures on the exact same backbone (`SimpleStories-30M`):
  - `std`       : Vanilla fine-tuned SimpleStories-30M (raw text in -> raw text out)
  - `kllm`      : KLLM static placeholders [ENT_1..64] + NeuralSymRouter (Cohen et al., 2026)
  - `gaugecore` : GaugeCore-LM (exact O(d_e) equivariant EquivPrefixBlock + CausalEquivCouplers
                  + DualSymPointerHead) + NeuralSymRouter (or optional oracle-span UB)

All three modes use the EXACT SAME prompt layout, the EXACT SAME `clean_wordpiece_text`
post-decoder, and the EXACT SAME `kfr.evaluate.classify` / `summarize` scoring harness.
"""
from __future__ import annotations

import json
import os
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import facts as Fx
from .evaluate import classify, extract_final, quoted_facts, summarize, _in_context
from .gauge_lm import GaugeCoreLM
from .kllm import add_kllm_tokens, bind_episode_kllm, render_kllm_tokens
from .sym_router import (
    FrozenPrefixEncoder,
    NeuralSymRouter,
    bind_episode_with_spans,
    clean_wordpiece_text,
)
from .traingen import SYS


def format_trace_prompt(context: str, question: str) -> str:
    ctx = context if (context and context.strip()) else "(no context)"
    return f"{SYS}\n\nContext: {ctx}\nQuestion: {question}\n"


def format_closedbook_prompt(question: str) -> str:
    return f"{question} Answer with a short phrase.\n"


def load_router(router_ckpt: str, base_name: str, device: torch.device):
    """Load frozen Layer-3 backbone encoder + trained zero-knowledge NeuralSymRouter."""
    ck = torch.load(router_ckpt, map_location="cpu", weights_only=False)
    tok_r = AutoTokenizer.from_pretrained(base_name)
    if tok_r.pad_token is None:
        tok_r.pad_token = tok_r.eos_token
    base_r = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float32).to(device).eval()
    prefix_enc = FrozenPrefixEncoder(base_r, n_layers=3).to(device).eval()
    router = NeuralSymRouter(
        d_model=ck["d_model"], n_struct=ck.get("n_struct", 7), d_hid=128, dropout=0.0
    ).to(device).eval()
    router.load_state_dict(ck["state_dict"])
    del base_r
    return router, prefix_enc, tok_r


def save_unified_checkpoint(out_dir: str, mode: str, model, tok, meta: Dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "gauge_meta.json"), "w") as f:
        json.dump({"mode": mode, **meta}, f, indent=2)
    if mode == "gaugecore":
        # Save HF base backbone cleanly AND GaugeCore equivariant module weights
        model.base.save_pretrained(os.path.join(out_dir, "base_hf"))
        payload = {
            "prefix_loop": model.prefix_loop.state_dict(),
            "causal_couplers": model.causal_couplers.state_dict(),
            "ptr_head": model.ptr_head.state_dict(),
            "config": {
                "split_layer": model.split_layer,
                "n_slots": model.n_slots,
                "d_e_min": model.d_e_min,
                "default_K": model.default_K,
                "use_zero_dilution": model.use_zero_dilution,
                "ptr_mode": model.ptr_mode,
                "dual_ent_heads": getattr(model, "dual_ent_heads", False),
                "use_copy_head": getattr(model, "use_copy_head", False),
            },
        }
        if getattr(model, "copy_head", None) is not None:
            payload["copy_head"] = model.copy_head.state_dict()
        torch.save(payload, os.path.join(out_dir, "gaugecore_modules.pt"))
    else:
        model.save_pretrained(os.path.join(out_dir, "base_hf"))


def load_unified_checkpoint(ckpt_dir: str, device: torch.device, dtype=torch.float32):
    with open(os.path.join(ckpt_dir, "gauge_meta.json")) as f:
        meta = json.load(f)
    mode = meta["mode"]
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        os.path.join(ckpt_dir, "base_hf"), torch_dtype=dtype
    ).to(device)
    if mode == "gaugecore":
        g = torch.load(os.path.join(ckpt_dir, "gaugecore_modules.pt"), map_location="cpu", weights_only=False)
        cfg = g["config"]
        model = GaugeCoreLM(
            base,
            tok,
            split_layer=cfg["split_layer"],
            n_slots=cfg["n_slots"],
            d_e_min=cfg["d_e_min"],
            default_K=cfg["default_K"],
            use_zero_dilution=cfg.get("use_zero_dilution", True),
            ptr_mode=cfg.get("ptr_mode", "dual"),
            dual_ent_heads=cfg.get("dual_ent_heads", False),
            use_copy_head=cfg.get("use_copy_head", False),
        ).to(device)
        model.prefix_loop.load_state_dict(g["prefix_loop"])
        model.causal_couplers.load_state_dict(g["causal_couplers"])
        model.ptr_head.load_state_dict(g["ptr_head"])
        if cfg.get("use_copy_head", False) and "copy_head" in g:
            model.copy_head.load_state_dict(g["copy_head"])
        model.eval()
        return mode, model, tok, meta
    base.eval()
    return mode, base, tok, meta


@torch.no_grad()
def generate_one(
    mode: str,
    model,
    tok,
    context: str,
    question: str,
    router: Optional[NeuralSymRouter],
    prefix_enc: Optional[FrozenPrefixEncoder],
    tok_r,
    device: torch.device,
    max_new_tokens: int = 120,
    style: str = "trace",
    K: Optional[int] = None,
    use_res_halt: bool = True,
    res_halt_tol: float = 0.015,
    override_spans: Optional[Tuple[List, List]] = None,
    id_permutation: Optional[Sequence[int]] = None,
) -> Tuple[str, Dict]:
    """Generate one answer string cleanly under `std`, `kllm`, or `gaugecore`."""
    p_fmt = (lambda c, q: format_closedbook_prompt(q)) if style == "closedbook" else format_trace_prompt

    if mode == "std":
        prompt = p_fmt(context, question)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        g = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        raw = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return clean_wordpiece_text(raw), {}

    if override_spans is not None:
        sp_c, sp_q = override_spans
    else:
        assert router is not None and prefix_enc is not None
        ctx_in = "" if style == "closedbook" else context
        sp_c, sp_q = router.predict_episode_spans(ctx_in, question, tok_r, prefix_enc, device)

    if mode == "kllm":
        ep = bind_episode_kllm(
            "" if style == "closedbook" else context,
            question,
            sp_c,
            sp_q,
            p_fmt,
            id_permutation=id_permutation,
        )
        enc = tok(ep.blinded_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        g = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = g[0][enc["input_ids"].shape[1]:].tolist()
        if tok.eos_token_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(tok.eos_token_id)]
        return render_kllm_tokens(gen_ids, ep, tok), {"num_symbols": ep.num_symbols}

    assert mode == "gaugecore"
    ep = bind_episode_with_spans(
        "" if style == "closedbook" else context,
        question,
        sp_c,
        sp_q,
        tok,
        model.sym_sg_id,
        model.sym_pl_id,
        p_fmt,
    )
    gen_toks, gen_syms, stats = model.generate_episode(
        ep.input_ids,
        ep.sym_ids,
        max_new_tokens=max_new_tokens,
        K=K,
        use_res_halt=use_res_halt,
        res_halt_tol=res_halt_tol,
    )
    from .sym_router import render_generated_tokens
    txt = render_generated_tokens(gen_toks, gen_syms, ep, tok, model.sym_sg_id, model.sym_pl_id)
    return txt, {"num_symbols": ep.num_symbols, **stats}


def evaluate_unified(
    mode: str,
    model,
    tok,
    items: Sequence[Dict],
    router: Optional[NeuralSymRouter],
    prefix_enc: Optional[FrozenPrefixEncoder],
    tok_r,
    device: torch.device,
    style: str = "trace",
    max_new_tokens: int = 120,
    K: Optional[int] = None,
    use_res_halt: bool = True,
    res_halt_tol: float = 0.015,
    span_fn: Optional[Callable[[Dict], Tuple[List, List]]] = None,
    id_perm_fn: Optional[Callable[[int], Sequence[int]]] = None,
) -> Tuple[Dict, Dict, List[Dict]]:
    """Evaluate a list of benchmark items using exact KFR scoring rules."""
    recs: List[Dict] = []
    for it in items:
        ov = span_fn(it) if span_fn is not None else None
        perm = id_perm_fn(it["id"]) if id_perm_fn is not None else None
        raw, info = generate_one(
            mode, model, tok, it["context"], it["question"],
            router, prefix_enc, tok_r, device,
            max_new_tokens=max_new_tokens, style=style,
            K=K, use_res_halt=use_res_halt, res_halt_tol=res_halt_tol,
            override_spans=ov, id_permutation=perm,
        )
        fin = extract_final(raw) if style == "trace" else raw
        rec = {
            "id": it["id"],
            "task": it["task"],
            "variant": it["variant"],
            "hops": it["hops"],
            "raw": raw,
            "final": fin,
            "gold": it["answer"],
            "label": classify(fin, it),
            **info,
        }
        if style == "trace":
            q = quoted_facts(raw)
            rec["n_quoted"] = len(q)
            rec["n_halluc"] = sum(not _in_context(s, it["context"]) for s in q)
        recs.append(rec)
    head, table = summarize(recs)
    return head, table, recs


def build_reading_heldout_items(n: int = 30, seed: int = 123) -> List[Dict]:
    """Exact same reading_heldout benchmark as scripts/reading_heldout.py (seed=123)."""
    TPL = ["{y} is the capital city of {x}.", "The seat of government of {x} is located in {y}."]
    the = ("United States", "Netherlands", "Philippines", "Czech Republic")
    d = lambda k: "the " + k if k in the else k
    rng = random.Random(seed)
    caps = list(Fx.CAPITALS.values())
    items = []
    for _ in range(n):
        ks = rng.sample(list(Fx.CAPITALS), rng.choice([3, 4]))
        i = rng.randrange(len(ks))
        for variant in ("F", "CF"):
            vals = [Fx.CAPITALS[k] for k in ks]
            if variant == "CF":
                vals = [rng.choice([c for c in caps if c != Fx.CAPITALS[k]]) for k in ks]
            t = rng.choice(TPL)
            ctx = " ".join(t.format(x=d(k), y=v) for k, v in zip(ks, vals))
            items.append({
                "id": len(items),
                "task": "lookup",
                "variant": variant,
                "hops": 1,
                "context": ctx,
                "question": f"Which city is the capital of {d(ks[i])}?",
                "answer": vals[i],
                "memory": [Fx.CAPITALS[ks[i]]] if variant == "CF" else None,
            })
    return items
