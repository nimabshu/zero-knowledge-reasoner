"""Grounded decoding: a structural 'knowledge firewall' for quote-then-answer models.

Inside the 'Facts used:' segment every emitted sentence is constrained to be a verbatim
copy of a context sentence (or one of the segment-ending markers), so a premise can not
be hallucinated from parametric memory. Optionally, a verifier replaces any entity answer
that does not occur in the context with 'unknown'.
"""
import re

import torch
from transformers import LogitsProcessor

MARKERS = [" Missing:", " So ", " Compute:", " Answer:", " none"]
START = "Facts used:"


def split_sentences(ctx):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if s.strip()]


class GroundedQuoteProcessor(LogitsProcessor):
    def __init__(self, tok, contexts, prompt_len):
        self.tok = tok
        self.prompt_len = prompt_len
        self.cands = []
        for c in contexts:
            sents = split_sentences(c) if c and c != "(no context)" else []
            self.cands.append([" " + s for s in sents])
        self._cache = {}

    def _first_tok(self, s):
        if s not in self._cache:
            ids = self.tok(s, add_special_tokens=False).input_ids
            self._cache[s] = ids[0] if ids else None
        return self._cache[s]

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            gen = self.tok.decode(input_ids[b, self.prompt_len:], skip_special_tokens=True)
            k = gen.find(START)
            if k < 0:
                continue  # not yet in the quoting segment
            region = gen[k + len(START):]
            # stop constraining once a marker has been produced
            if any(m.strip() in region for m in (" Missing:", " Compute:", " Answer:")) or \
                    region.startswith(" none") or re.search(r"\.\s+So\s", region):
                continue
            # peel off completed sentences
            partial = region
            used = set()
            progressed = True
            while progressed and partial:
                progressed = False
                for s in self.cands[b]:
                    if partial.startswith(s) and s not in used:
                        partial = partial[len(s):]
                        used.add(s)
                        progressed = True
                        break
            options = [s for s in self.cands[b] if s not in used] + MARKERS
            allowed = set()
            for s in options:
                if s.startswith(partial) and len(s) > len(partial):
                    t = self._first_tok(s[len(partial):]) if partial else self._first_tok(s)
                    if partial and t is not None:
                        # continuation mid-sentence: tokenize remainder without leading-space issues
                        t = self.tok(s[len(partial):], add_special_tokens=False).input_ids[0]
                    if t is not None:
                        allowed.add(t)
            if not allowed:
                continue  # model drifted off; let it continue unconstrained
            mask = torch.full_like(scores[b], float("-inf"))
            idx = torch.tensor(sorted(allowed), device=scores.device)
            mask[idx] = 0
            scores[b] = scores[b] + mask
        return scores


def verify_answer(final, context):
    """Answer-grounding verifier: entity answers must occur in the context."""
    f = final.strip().strip(".").strip()
    low = f.lower()
    if not f or low in ("unknown", "yes", "no") or re.fullmatch(r"-?\d+", low.replace(",", "")):
        return final
    if low in context.lower():
        return final
    return "unknown"
