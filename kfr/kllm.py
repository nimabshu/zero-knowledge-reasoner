"""Faithful KLLM Static-Placeholder Baseline (`kfr/kllm.py`) for Matched Comparison.

Implements the Knowledgeless Language Model paradigm (Cohen et al., arXiv:2607.12831, Jul 2026)
on the exact same backbone (`SimpleStories-30M`) and exact same zero-knowledge `NeuralSymRouter`
spans as `GaugeCore-LM`, replacing detected spans with sequential static text placeholder tokens
`[ENT_1], [ENT_2], ..., [ENT_64]` (and plural `[ENT_1_PL], ...`) inside a standard causal LM
(NO O(d_e) equivariant registers, NO EquivPrefixBlock, NO zero-dilution G_ent, NO pointer head).

Why 64 placeholder slots are registered in the tokenizer:
  During standard training (episodes with M <= 15 entities), only slots [ENT_1..15] receive
  gradient updates. At haystack test time (M = 25..60 entities), slots [ENT_17..60] exist
  without crashing, cleanly revealing static-placeholder OOD degradation vs GaugeCore-LM's
  exact O(d_e) dynamic-subspace generalization.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import torch

from .sym_router import (
    BoundEpisode,
    align_target_symbols,
    canonical_stem,
    clean_wordpiece_text,
    is_plural_surface,
)

MAX_KLLM_SLOTS = 64


def kllm_token(eid: int, plural: bool = False) -> str:
    idx = max(1, min(eid, MAX_KLLM_SLOTS))
    return f"[ENT_{idx}_PL]" if plural else f"[ENT_{idx}]"


def add_kllm_tokens(base_model, tok) -> Dict[str, int]:
    """Register [ENT_1..64] and [ENT_1_PL..64_PL] tokens initialized from 'thing'/'things' + tiny noise."""
    sg_toks = [kllm_token(i, False) for i in range(1, MAX_KLLM_SLOTS + 1)]
    pl_toks = [kllm_token(i, True) for i in range(1, MAX_KLLM_SLOTS + 1)]
    added = tok.add_special_tokens({"additional_special_tokens": sg_toks + pl_toks})
    if added > 0:
        base_model.resize_token_embeddings(len(tok))
        with torch.no_grad():
            E = base_model.get_input_embeddings().weight
            a_sg = tok("thing", add_special_tokens=False).input_ids
            a_pl = tok("things", add_special_tokens=False).input_ids
            base_sg = E[a_sg].mean(dim=0) if a_sg else E.mean(dim=0)
            base_pl = E[a_pl].mean(dim=0) if a_pl else E.mean(dim=0)
            g = torch.Generator().manual_seed(12345)
            std = float(E.float().std().item()) * 0.15
            for i in range(1, MAX_KLLM_SLOTS + 1):
                tid_s = tok.convert_tokens_to_ids(kllm_token(i, False))
                tid_p = tok.convert_tokens_to_ids(kllm_token(i, True))
                E[tid_s] = (base_sg.float() + std * torch.randn(E.shape[1], generator=g)).to(E.dtype)
                E[tid_p] = (base_pl.float() + std * torch.randn(E.shape[1], generator=g)).to(E.dtype)
    return {t: tok.convert_tokens_to_ids(t) for t in sg_toks + pl_toks}


def replace_spans_kllm(
    text: str,
    spans: Sequence[Tuple[int, int, str]],
    canon_to_id: Dict[str, int],
    id_to_sg: Dict[int, str],
    id_to_pl: Dict[int, str],
    allow_new: bool = True,
    id_permutation: Sequence[int] | None = None,
) -> str:
    """Replace spans with sequential [ENT_k] / [ENT_k_PL] static placeholder tokens."""
    if not spans:
        return text
    sorted_spans = sorted(spans, key=lambda x: x[0])
    pieces: List[str] = []
    cur = 0
    for a, b, s_txt in sorted_spans:
        if a < cur:
            continue
        ck = canonical_stem(s_txt)
        if not ck:
            continue
        if ck not in canon_to_id:
            if not allow_new:
                continue
            raw_idx = len(canon_to_id) + 1
            eid = id_permutation[raw_idx - 1] if (id_permutation is not None and raw_idx - 1 < len(id_permutation)) else raw_idx
            canon_to_id[ck] = eid
        eid = canon_to_id[ck]
        pl = is_plural_surface(s_txt)
        clean_surface = s_txt.strip()
        if allow_new:
            if pl:
                id_to_pl[eid] = clean_surface
                id_to_sg.setdefault(eid, clean_surface)
            else:
                id_to_sg[eid] = clean_surface
                id_to_pl.setdefault(eid, clean_surface)
        pieces.append(text[cur:a])
        pieces.append(kllm_token(eid, pl))
        cur = b
    pieces.append(text[cur:])
    return "".join(pieces)


def bind_episode_kllm(
    context: str,
    question: str,
    spans_ctx: Sequence[Tuple[int, int, str]],
    spans_q: Sequence[Tuple[int, int, str]],
    prompt_formatter,
    id_permutation: Sequence[int] | None = None,
) -> BoundEpisode:
    """Bind spans into a KLLM static-placeholder BoundEpisode."""
    canon_to_id: Dict[str, int] = {}
    id_to_sg: Dict[int, str] = {}
    id_to_pl: Dict[int, str] = {}
    b_ctx = replace_spans_kllm(context, spans_ctx, canon_to_id, id_to_sg, id_to_pl, True, id_permutation)
    b_q = replace_spans_kllm(question, spans_q, canon_to_id, id_to_sg, id_to_pl, True, id_permutation)
    return BoundEpisode(
        raw_context=context,
        raw_question=question,
        blinded_prompt=prompt_formatter(b_ctx, b_q),
        canon_to_id=canon_to_id,
        id_to_sg=id_to_sg,
        id_to_pl=id_to_pl,
        detected_spans_ctx=list(spans_ctx),
        detected_spans_q=list(spans_q),
    )


def align_target_kllm(target_text: str, ep: BoundEpisode) -> str:
    """Replace prompt-known entities in target_text with their exact KLLM [ENT_k] / [ENT_k_PL] tokens."""
    blind_sym, meta = align_target_symbols(target_text, ep.canon_to_id, ep.id_to_sg, ep.id_to_pl)
    if not meta:
        return target_text
    idx = 0

    def _sub(m):
        nonlocal idx
        eid, pl = meta[idx]
        idx += 1
        return kllm_token(eid, pl)

    return re.sub(r"\[SYM_PL\]|\[SYM\]", _sub, blind_sym)


_KLLM_PAT = re.compile(r"\[ENT_(\d+)(_PL)?\]")


def render_kllm_tokens(gen_ids: Sequence[int], ep: BoundEpisode, tok) -> str:
    """Decode generated KLLM token IDs, substituting [ENT_k] / [ENT_k_PL] back to verbatim text."""
    # Decode piece-by-piece around special placeholder tokens so skip_special_tokens doesn't drop them!
    pieces: List[str] = []
    buf: List[int] = []

    def flush():
        if buf:
            pieces.append(tok.decode(buf, skip_special_tokens=True))
            buf.clear()

    for tid in gen_ids:
        raw_tok = tok.convert_ids_to_tokens(int(tid)) or ""
        m = _KLLM_PAT.fullmatch(raw_tok)
        if m:
            flush()
            eid = int(m.group(1))
            pl = bool(m.group(2))
            surf = ep.render_symbol(eid, plural=pl)
            if pieces and pieces[-1] and not pieces[-1][-1].isspace() and pieces[-1][-1] not in ('"', "'", "(", "["):
                pieces.append(" " + surf)
            else:
                pieces.append(surf)
        else:
            if not buf and pieces and pieces[-1] and pieces[-1][-1].isalnum():
                txt = tok.decode([int(tid)], skip_special_tokens=True)
                if txt and txt[0].isalnum() and not raw_tok.startswith("##"):
                    pieces.append(" ")
            buf.append(int(tid))
    flush()
    return clean_wordpiece_text("".join(pieces))
