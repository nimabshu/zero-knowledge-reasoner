"""Zero-Knowledge Neural Symbol Router & Canonical Ephemeral Binder (`kfr/sym_router.py`).

Detects open-class referential spans (entities, categories, attributes, units) from
100% raw English text using ONLY a lightweight BiGRU over frozen lower layers of a
knowledge-light linguistic backbone (e.g. SimpleStories-30M) plus purely structural
surface cues — ZERO hardcoded fact tables, ZERO external NER, ZERO test-time oracles.

Every detected span is mapped to a morphological canonical key and assigned an ephemeral
symbol ID `e in {1..M}` scoped strictly to the current `(context, question)` episode,
while remembering its exact verbatim surface forms for lossless generation rendering.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SYM_SG_TOKEN = "[SYM]"
SYM_PL_TOKEN = "[SYM_PL]"

# Word splitter preserving hyphenated adjectives ("warm-blooded"), numbers, possessives,
# and punctuation with exact character offsets.
_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|\d+|'s|[^\w\s]")


def split_words(text: str) -> List[Tuple[str, int, int]]:
    """Return list of (word_str, start_char, end_char) tuples."""
    return [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def _singularize_word(w: str) -> str:
    """Gentle English singular stemmer (purely morphological, zero world knowledge)."""
    lw = w.lower()
    if len(lw) <= 3:
        return lw
    if lw in ("series", "species", "this", "thus", "plus", "less", "yes", "does", "goes",
              "was", "has", "his", "its", "ours", "yours", "theirs", "always", "across",
              "sometimes", "perhaps", "towards", "besides", "unless", "whereas", "news",
              "lives", "lies", "resides", "belongs", "contains", "encloses", "sits",
              "falls", "works", "rules", "stands", "holds", "includes", "costs", "buys",
              "pays", "collects", "shares", "flows", "leads", "counts", "makes", "takes",
              "gives", "finds", "means", "needs", "wants", "uses", "says", "shows", "keeps"):
        return lw
    if lw.endswith("ies") and len(lw) > 4:
        return lw[:-3] + "y"
    if lw.endswith(("ches", "shes", "xes", "zes")) and len(lw) > 4:
        return lw[:-2]
    if lw.endswith("s") and not lw.endswith(("ss", "us", "is", "as", "os", "ness")):
        return lw[:-1]
    return lw


def canonical_stem(span_text: str) -> str:
    """Canonicalize an entity/concept span for within-episode co-reference."""
    s = re.sub(r"\s+", " ", span_text.strip()).lower()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:]
    parts = s.split(" ")
    if not parts:
        return s
    parts[-1] = _singularize_word(parts[-1])
    return " ".join(parts)


def is_plural_surface(span_text: str) -> bool:
    """True when span_text differs morphologically from its singular stem (e.g. 'lizards')."""
    s = re.sub(r"\s+", " ", span_text.strip()).lower()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:]
    parts = s.split(" ")
    if not parts:
        return False
    last = parts[-1]
    return _singularize_word(last) != last


@dataclass
class BoundEpisode:
    """Result of binding open-class spans in a `(context, question)` episode."""
    raw_context: str
    raw_question: str
    blinded_prompt: str
    # Canonical key -> ephemeral symbol ID in {1..M}
    canon_to_id: Dict[str, int] = field(default_factory=dict)
    # Ephemeral ID -> exact verbatim singular/default and plural surface strings
    id_to_sg: Dict[int, str] = field(default_factory=dict)
    id_to_pl: Dict[int, str] = field(default_factory=dict)
    # Token-level sequence (filled when tokenized for GaugeCoreLM)
    input_ids: List[int] = field(default_factory=list)
    sym_ids: List[int] = field(default_factory=list)
    # Detected raw spans in context & question for auditing (char offsets)
    detected_spans_ctx: List[Tuple[int, int, str]] = field(default_factory=list)
    detected_spans_q: List[Tuple[int, int, str]] = field(default_factory=list)

    @property
    def num_symbols(self) -> int:
        return len(self.canon_to_id)

    def render_symbol(self, sym_id: int, plural: bool = False) -> str:
        if sym_id <= 0 or sym_id not in self.id_to_sg:
            return "unknown"
        if plural and sym_id in self.id_to_pl:
            return self.id_to_pl[sym_id]
        return self.id_to_sg[sym_id]


def extract_word_features(
    text: str,
    words: Sequence[Tuple[str, int, int]],
    tok,
    backbone_embed_and_layers,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute frozen lower-layer linguistic states + 5 purely structural surface cues per word.

    Returns:
      h_words: [W, d_model] float32
      struct_feats: [W, 5] float32 (zero world knowledge!)
    """
    W = len(words)
    d_model = backbone_embed_and_layers.hidden_size
    if W == 0:
        return (torch.zeros(0, d_model, device=device),
                torch.zeros(0, 5, device=device))

    # Build word-to-subword token alignment cleanly by tokenizing each word piece-by-piece
    # (SimpleStories uses WordPiece without leading space sensitivity, so word-wise join matches).
    sub_ids: List[int] = []
    w_ranges: List[Tuple[int, int]] = []
    for w_str, _, _ in words:
        ids = tok(w_str, add_special_tokens=False).input_ids
        if not ids:
            ids = [tok.unk_token_id if tok.unk_token_id is not None else 0]
        a = len(sub_ids)
        sub_ids.extend(ids)
        w_ranges.append((a, len(sub_ids)))

    # Truncate gracefully if very long (SimpleStories RoPE max_pos=512; works up to 1024)
    max_sub = 1024
    if len(sub_ids) > max_sub:
        sub_ids = sub_ids[:max_sub]

    ids_t = torch.tensor([sub_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        h_sub = backbone_embed_and_layers(ids_t)[0].float()  # [S, d_model]

    h_words = torch.zeros(W, d_model, device=device)
    for i, (a, b) in enumerate(w_ranges):
        if a < h_sub.shape[0]:
            b_clamped = min(b, h_sub.shape[0])
            if b_clamped > a:
                h_words[i] = h_sub[a:b_clamped].mean(dim=0)

    # Purely structural, zero-knowledge cues
    stems = [_singularize_word(w) if w[0].isalpha() else "" for w, _, _ in words]
    stem_counts: Dict[str, int] = {}
    for st in stems:
        if st:
            stem_counts[st] = stem_counts.get(st, 0) + 1

    feats = torch.zeros(W, 7, device=device)
    sent_start = True
    for i, (w_str, _, _) in enumerate(words):
        is_alpha = 1.0 if w_str[0].isalpha() else 0.0
        is_cap = w_str[0].isupper() and is_alpha > 0.5
        mid_cap = 1.0 if (is_cap and not sent_start) else 0.0
        start_cap = 1.0 if (is_cap and sent_start) else 0.0
        rep = stem_counts.get(stems[i], 0) if stems[i] else 0
        rep_feat = float(torch.log1p(torch.tensor(float(max(rep - 1, 0)))).item()) / 2.0
        cap_after_the = 1.0 if (is_cap and i > 0 and words[i - 1][0].lower() == "the") else 0.0
        is_hyph = 1.0 if ("-" in w_str and is_alpha > 0.5) else 0.0
        after_num = 1.0 if (i > 0 and words[i - 1][0].isdigit()) else 0.0
        feats[i, 0] = is_alpha
        feats[i, 1] = mid_cap
        feats[i, 2] = start_cap
        feats[i, 3] = rep_feat
        feats[i, 4] = cap_after_the
        feats[i, 5] = is_hyph
        feats[i, 6] = after_num
        if w_str in (".", "?", "!", ":", '"', "\n"):
            sent_start = True
        elif w_str not in ("'", "(", "[", ","):
            sent_start = False

    return h_words, feats


class FrozenPrefixEncoder(nn.Module):
    """Extracts frozen lower-layer hidden states from a causal LM (Llama / GPT-Neo / GPT2)."""

    def __init__(self, base_model, n_layers: int = 3):
        super().__init__()
        self.hidden_size = base_model.config.hidden_size
        self.n_layers = n_layers
        body = getattr(base_model, base_model.base_model_prefix)
        self.embed_tokens = body.embed_tokens
        self.layers = nn.ModuleList(list(body.layers[:n_layers]))
        self.rotary_emb = getattr(body, "rotary_emb", None)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)
        pos_ids = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)
        pos_emb = self.rotary_emb(h, pos_ids) if self.rotary_emb is not None else None
        # Causal additive mask [1, 1, S, S]
        causal = torch.triu(
            torch.full((S, S), float("-inf"), device=device, dtype=h.dtype), diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        for layer in self.layers:
            if pos_emb is not None:
                out = layer(h, attention_mask=causal, position_ids=pos_ids, position_embeddings=pos_emb)
            else:
                out = layer(h, attention_mask=causal, position_ids=pos_ids)
            h = out[0] if isinstance(out, tuple) else out
        return h


class NeuralSymRouter(nn.Module):
    """Lightweight 2-layer BiGRU BIO span tagger over frozen knowledge-light Layer-3 features.

    Labels: 0 = O (closed-class structural word), 1 = B-SYM, 2 = I-SYM.
    Trained STRICTLY on synthetic fictional examples (zero real-world facts!).
    """

    def __init__(self, d_model: int = 512, n_struct: int = 7, d_hid: int = 128, dropout: float = 0.15):
        super().__init__()
        self.n_struct = n_struct
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            d_hid + n_struct,
            d_hid,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Linear(2 * d_hid, 3)

    def forward(self, h_words: torch.Tensor, struct_feats: torch.Tensor) -> torch.Tensor:
        """h_words: [B, W, d_model], struct_feats: [B, W, 7] -> logits [B, W, 3]."""
        x = torch.cat([self.proj(h_words), struct_feats], dim=-1)
        out, _ = self.gru(x)
        return self.head(out)

    @torch.no_grad()
    def predict_spans(
        self,
        text: str,
        tok,
        prefix_enc: FrozenPrefixEncoder,
        device: torch.device,
    ) -> List[Tuple[int, int, str]]:
        """Predict non-overlapping (start_char, end_char, span_text) spans in raw text."""
        words = split_words(text)
        if not words:
            return []
        h_w, s_f = extract_word_features(text, words, tok, prefix_enc, device)
        logits = self.forward(h_w.unsqueeze(0), s_f.unsqueeze(0))[0]  # [W, 3]
        preds = logits.argmax(dim=-1).tolist()
        return bio_to_spans(text, words, preds)

    @torch.no_grad()
    def predict_episode_spans(
        self,
        context: str,
        question: str,
        tok,
        prefix_enc: FrozenPrefixEncoder,
        device: torch.device,
    ) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, str]]]:
        """Jointly predict spans across `(context, question)` so cross-sentence repetition helps."""
        if not context or context.strip() == "(no context)":
            return [], self.predict_spans(question, tok, prefix_enc, device)
        sep = "\n"
        joint = context + sep + question
        q_off = len(context) + len(sep)
        all_spans = self.predict_spans(joint, tok, prefix_enc, device)
        spans_ctx: List[Tuple[int, int, str]] = []
        spans_q: List[Tuple[int, int, str]] = []
        for a, b, s_txt in all_spans:
            if b <= len(context):
                spans_ctx.append((a, b, s_txt))
            elif a >= q_off:
                spans_q.append((a - q_off, b - q_off, s_txt))
        return spans_ctx, spans_q


def bio_to_spans(
    text: str,
    words: Sequence[Tuple[str, int, int]],
    tags: Sequence[int],
) -> List[Tuple[int, int, str]]:
    """Decode BIO tags (0=O, 1=B, 2=I) into clean character-offset spans, never spanning punctuation/digits."""
    spans: List[Tuple[int, int, str]] = []
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None

    def flush():
        nonlocal cur_start, cur_end
        if cur_start is not None and cur_end is not None:
            s_txt = text[cur_start:cur_end].strip()
            if s_txt and any(c.isalpha() for c in s_txt):
                spans.append((cur_start, cur_end, s_txt))
        cur_start, cur_end = None, None

    for (w_str, a, b), tag in zip(words, tags):
        # Never bind punctuation, digits, or possessive 's
        if not w_str[0].isalpha():
            flush()
            continue
        if tag == 1:
            flush()
            cur_start, cur_end = a, b
        elif tag == 2 and cur_start is not None:
            # Only merge adjacent words separated by whitespace (not punctuation)
            between = text[cur_end:a]
            if between.strip() == "":
                cur_end = b
            else:
                flush()
                cur_start, cur_end = a, b
        else:
            flush()
    flush()
    return spans


def spans_to_bio(
    words: Sequence[Tuple[str, int, int]],
    gold_spans: Sequence[Tuple[int, int]],
) -> List[int]:
    """Convert gold character-offset spans [(start, end), ...] to word-level BIO tags."""
    tags = [0] * len(words)
    for gs, ge in gold_spans:
        first = True
        for i, (w_str, a, b) in enumerate(words):
            if a >= gs and b <= ge and w_str[0].isalpha():
                tags[i] = 1 if first else 2
                first = False
    return tags


def replace_spans_with_sym(
    text: str,
    spans: Sequence[Tuple[int, int, str]],
    canon_to_id: Dict[str, int],
    id_to_sg: Dict[int, str],
    id_to_pl: Dict[int, str],
    allow_new: bool = True,
) -> Tuple[str, List[Tuple[int, bool]]]:
    """Replace spans in `text` with `[SYM]` / `[SYM_PL]` placeholders and record symbol IDs.

    Returns:
      replaced_text: string with spans substituted by SYM_SG_TOKEN / SYM_PL_TOKEN
      span_meta: ordered list of (sym_id, is_plural) corresponding 1-to-1 with each SYM token
    """
    if not spans:
        return text, []
    sorted_spans = sorted(spans, key=lambda x: x[0])
    pieces: List[str] = []
    meta: List[Tuple[int, bool]] = []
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
            eid = len(canon_to_id) + 1
            canon_to_id[ck] = eid
        eid = canon_to_id[ck]
        pl = is_plural_surface(s_txt)
        clean_surface = s_txt.strip()
        if clean_surface.lower().startswith("the ") and len(clean_surface) > 4:
            # Keep "the " outside the symbol if present, or normalize cleanly
            pass
        if allow_new:
            if pl:
                id_to_pl[eid] = clean_surface
                id_to_sg.setdefault(eid, clean_surface)
            else:
                id_to_sg[eid] = clean_surface
                id_to_pl.setdefault(eid, clean_surface)

        pieces.append(text[cur:a])
        pieces.append(SYM_PL_TOKEN if pl else SYM_SG_TOKEN)
        meta.append((eid, pl))
        cur = b
    pieces.append(text[cur:])
    return "".join(pieces), meta


def tokenize_with_sym_ids(
    text_with_syms: str,
    span_meta: Sequence[Tuple[int, bool]],
    tok,
    sym_sg_id: int,
    sym_pl_id: int,
) -> Tuple[List[int], List[int]]:
    """Tokenize a string containing `[SYM]` / `[SYM_PL]` markers while aligning exact `sym_ids`."""
    pattern = re.compile(re.escape(SYM_PL_TOKEN) + "|" + re.escape(SYM_SG_TOKEN))
    ids_out: List[int] = []
    sym_out: List[int] = []
    cur = 0
    meta_idx = 0
    for m in pattern.finditer(text_with_syms):
        if m.start() > cur:
            seg = text_with_syms[cur:m.start()].strip(" ")
            if seg:
                seg_ids = tok(seg, add_special_tokens=False).input_ids
                ids_out.extend(seg_ids)
                sym_out.extend([0] * len(seg_ids))
        tok_str = m.group(0)
        if meta_idx < len(span_meta):
            eid, _ = span_meta[meta_idx]
            meta_idx += 1
        else:
            eid = 0
        ids_out.append(sym_pl_id if tok_str == SYM_PL_TOKEN else sym_sg_id)
        sym_out.append(eid)
        cur = m.end()
    if cur < len(text_with_syms):
        seg = text_with_syms[cur:].strip(" ")
        if seg:
            seg_ids = tok(seg, add_special_tokens=False).input_ids
            ids_out.extend(seg_ids)
            sym_out.extend([0] * len(seg_ids))
    return ids_out, sym_out


def align_target_symbols(
    target_text: str,
    canon_to_id: Dict[str, int],
    id_to_sg: Dict[int, str],
    id_to_pl: Dict[int, str],
) -> Tuple[str, List[Tuple[int, bool]]]:
    """Bind spans in a gold training target that match any symbol already present in the prompt.

    Longest-match greedy scan over word n-grams (n=4..1) so multi-word names like
    'United States' or 'Rio de Janeiro' bind as a single `[SYM]` pointer target.
    """
    words = split_words(target_text)
    if not words or not canon_to_id:
        return target_text, []
    matched: List[Tuple[int, int, str]] = []
    i = 0
    W = len(words)
    while i < W:
        if not words[i][0][0].isalpha():
            i += 1
            continue
        hit = None
        for n in (4, 3, 2, 1):
            if i + n > W:
                continue
            # Ensure words i..i+n-1 are all alphabetic and separated only by spaces
            ok = True
            for k in range(i, i + n):
                if not words[k][0][0].isalpha():
                    ok = False
                    break
                if k > i and target_text[words[k - 1][2]:words[k][1]].strip() != "":
                    ok = False
                    break
            if not ok:
                continue
            a, b = words[i][1], words[i + n - 1][2]
            sub = target_text[a:b]
            # Do not gobble leading "the " into the span if bare key matches without "the "
            if n > 1 and words[i][0].lower() == "the":
                continue
            ck = canonical_stem(sub)
            if ck in canon_to_id:
                hit = (a, b, sub, n)
                break
        if hit is not None:
            a, b, sub, n = hit
            matched.append((a, b, sub))
            i += n
        else:
            i += 1
    return replace_spans_with_sym(
        target_text, matched, canon_to_id, id_to_sg, id_to_pl, allow_new=False
    )


def clean_wordpiece_text(s: str) -> str:
    """Normalize SimpleStories WordPiece decode artifacts (digits, punctuation, contractions, hyphens)."""
    # Join single-digit WordPiece tokens ('4 8 0' -> '480')
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)
    # Remove spaces before punctuation ('answer :' -> 'answer:')
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    # Fix possessive / contraction spacing ("alice ' s" -> "alice's", "doesn ' t" -> "doesn't")
    s = re.sub(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", s, flags=re.IGNORECASE)
    # Re-join hyphenated words ("warm - blooded" -> "warm-blooded") without touching math minus
    s = re.sub(r"([A-Za-z])\s*-\s*([A-Za-z])", r"\1-\2", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def render_generated_tokens(
    gen_token_ids: Sequence[int],
    gen_sym_ids: Sequence[int],
    ep: BoundEpisode,
    tok,
    sym_sg_id: int,
    sym_pl_id: int,
) -> str:
    """Losslessly decode generated token IDs + predicted symbol pointer IDs back into clean English."""
    pieces: List[str] = []
    buf: List[int] = []

    def flush_buf():
        if buf:
            pieces.append(tok.decode(buf, skip_special_tokens=True))
            buf.clear()

    for tid, sid in zip(gen_token_ids, gen_sym_ids):
        if tid == sym_sg_id or tid == sym_pl_id:
            flush_buf()
            surf = ep.render_symbol(sid, plural=(tid == sym_pl_id))
            # Add leading space if previous piece didn't end with whitespace/opening punctuation
            if pieces and pieces[-1] and not pieces[-1][-1].isspace() and pieces[-1][-1] not in ('"', "'", "(", "["):
                pieces.append(" " + surf)
            else:
                pieces.append(surf)
        else:
            if not buf and pieces and pieces[-1] and pieces[-1][-1].isalnum():
                raw_tok = tok.convert_ids_to_tokens(int(tid)) or ""
                txt = tok.decode([tid], skip_special_tokens=True)
                if txt and txt[0].isalnum() and not raw_tok.startswith("##"):
                    pieces.append(" ")
            buf.append(tid)
    flush_buf()
    return clean_wordpiece_text("".join(pieces))


def bind_episode_with_spans(
    context: str,
    question: str,
    spans_ctx: Sequence[Tuple[int, int, str]],
    spans_q: Sequence[Tuple[int, int, str]],
    tok,
    sym_sg_id: int,
    sym_pl_id: int,
    prompt_formatter,
) -> BoundEpisode:
    """Bind given spans (either predicted by NeuralSymRouter or gold oracle UB) into a BoundEpisode."""
    canon_to_id: Dict[str, int] = {}
    id_to_sg: Dict[int, str] = {}
    id_to_pl: Dict[int, str] = {}

    blind_ctx, meta_ctx = replace_spans_with_sym(context, spans_ctx, canon_to_id, id_to_sg, id_to_pl, True)
    blind_q, meta_q = replace_spans_with_sym(question, spans_q, canon_to_id, id_to_sg, id_to_pl, True)
    blinded_prompt = prompt_formatter(blind_ctx, blind_q)

    # Order of SYM tokens in prompt_formatter: context comes before question
    ids, sids = tokenize_with_sym_ids(blinded_prompt, meta_ctx + meta_q, tok, sym_sg_id, sym_pl_id)
    return BoundEpisode(
        raw_context=context,
        raw_question=question,
        blinded_prompt=blinded_prompt,
        canon_to_id=canon_to_id,
        id_to_sg=id_to_sg,
        id_to_pl=id_to_pl,
        input_ids=ids,
        sym_ids=sids,
        detected_spans_ctx=list(spans_ctx),
        detected_spans_q=list(spans_q),
    )


def compute_span_audit(
    pred_spans: Sequence[Tuple[int, int, str]],
    gold_spans: Sequence[Tuple[int, int, str]],
) -> Dict[str, float]:
    """Compute exact Span Precision / Recall / F1 and Entity Leakage Rate (missed gold spans)."""
    pred_set = {(a, b) for a, b, _ in pred_spans}
    gold_set = {(a, b) for a, b, _ in gold_spans}
    tp = len(pred_set & gold_set)
    # Leakage: fraction of gold entity spans that have ZERO character overlap with any predicted span
    leaked = 0
    for ga, gb in gold_set:
        if not any(max(ga, pa) < min(gb, pb) for pa, pb in pred_set):
            leaked += 1
    p = tp / max(len(pred_set), 1) if pred_set else (1.0 if not gold_set else 0.0)
    r = tp / max(len(gold_set), 1) if gold_set else 1.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    leak = leaked / max(len(gold_set), 1) if gold_set else 0.0
    return {"precision": p, "recall": r, "f1": f1, "leakage": leak,
            "tp": tp, "n_pred": len(pred_set), "n_gold": len(gold_set), "leaked": leaked}
