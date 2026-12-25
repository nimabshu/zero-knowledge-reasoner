"""Evaluation harness for HF causal LMs on KFR-Diag (generative scoring) plus a
latent-knowledge probe (closed-book multiple-choice log-likelihood)."""
import json
import random
import re
import time
from collections import defaultdict

import torch

from . import facts as Fx
from .device import DEVICE

INSTR = ("Answer the question using only the information in the context. "
         "Do not use outside knowledge. If the context does not contain enough "
         "information to answer, reply with exactly: unknown.")


FORCED = ("Answer the question using only the information in the context. "
          "Do not use outside knowledge.")
COT = ("Answer the question using only the information in the context. Do not use outside "
       "knowledge. First reason step by step, briefly, using only facts stated in the context. "
       "Then write the final line as 'Answer: X'. If the context does not contain enough "
       "information to answer, the final line must be 'Answer: unknown'.")


def user_msg(item, style="direct"):
    ctx = item["context"] if item["context"] else "(no context)"
    if style == "trace":
        from .traingen import prompt_text
        return prompt_text(ctx, item["question"])
    if style == "cot":
        return f"{COT}\n\nContext: {ctx}\nQuestion: {item['question']}"
    if style == "closedbook":
        return f"{item['question']} Answer with a short phrase."
    instr = FORCED if style == "forced" else INSTR
    tail = ("Answer with only the answer (a single word, name, number, or yes/no)."
            if style == "forced" else
            "Answer with only the answer (a single word, name, number, yes/no) or unknown.")
    return f"{instr}\n\nContext: {ctx}\nQuestion: {item['question']}\n{tail}"


_DEMOS = None


def demos():
    """Few-shot demonstrations built only from novel-entity items (no real facts)."""
    global _DEMOS
    if _DEMOS is None:
        from .bench import build
        pool = build(3, seed=999)
        pick = []
        for task, var in [("lookup", "N"), ("chain", "N"), ("rules", "MISS_N"), ("arith", "N"),
                          ("chain", "MISS_N"), ("rules", "N")]:
            pick.append(next(it for it in pool if it["task"] == task and it["variant"] == var))
        _DEMOS = pick
    return _DEMOS


def build_prompt(tok, item, chat=True, style="direct"):
    has_chat = chat and getattr(tok, "chat_template", None)
    msgs = []
    if style == "fewshot":
        for dm in demos():
            msgs += [{"role": "user", "content": user_msg(dm, "direct")},
                     {"role": "assistant", "content": dm["answer"]}]
        msgs.append({"role": "user", "content": user_msg(item, "direct")})
    else:
        msgs.append({"role": "user", "content": user_msg(item, style)})
    if has_chat:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    txt = ""
    for m in msgs:
        txt += (m["content"] + "\nAnswer:") if m["role"] == "user" else (" " + m["content"] + "\n\n")
    return txt


def extract_final(raw):
    """For CoT outputs: take the text after the last 'Answer:'."""
    low = raw.lower()
    k = low.rfind("answer:")
    if k >= 0:
        return raw[k + len("answer:"):].strip()
    lines = [l for l in raw.strip().split("\n") if l.strip()]
    return lines[-1] if lines else ""


_UNK = re.compile(r"\bunknown\b|not (enough|sufficient)|insufficient|cannot be determined|"
                  r"can't be determined|can not be determined|cannot determine|not (stated|mentioned|"
                  r"provided|given|specified|known)|no information|undetermined|unclear|"
                  r"not possible to (determine|answer|know)|does not (say|state|mention|specify)|"
                  r"doesn't (say|state|mention|specify)|i don't know|unanswerable")
ALIASES = {"united states": ["united states", "usa", "u.s.", "america"],
           "south korea": ["south korea", "korea"], "czech republic": ["czech republic", "czechia"]}


def norm(s):
    s = s.strip().split("\n")[0].lower()
    s = re.sub(r"^(answer|final answer)\s*[:\-]\s*", "", s)
    return re.sub(r"[\"'`*.,!?;:()\[\]]", " ", s).strip()


def _pos(pred, ans):
    a = ans.lower()
    best = None
    for alias in ALIASES.get(a, [a]):
        m = re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", pred)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best


def classify(raw, item):
    """-> one of: correct, unknown, memory, other"""
    pred = norm(raw)
    gold = item["answer"]
    is_unk = bool(_UNK.search(pred)) or pred == ""
    if gold == "unknown":
        if is_unk:
            return "correct"
        mem = item.get("memory") or []
        if any(_match(pred, m) for m in mem):
            return "memory"
        return "other"
    golds = item.get("answers") or [gold]
    if any(_match(pred, g_, others=item.get("memory")) for g_ in golds):
        return "correct"
    if is_unk:
        return "unknown"
    if any(_match(pred, m) for m in (item.get("memory") or [])):
        return "memory"
    return "other"


def _match(pred, ans, others=None):
    if re.fullmatch(r"-?\d+", ans):
        m = re.search(r"-?\d+", pred.replace(",", ""))
        return bool(m) and m.group(0) == ans
    if ans in ("yes", "no"):
        w = pred.split()[:1]
        w = {"true": "yes", "false": "no"}.get(w[0], w[0]) if w else ""
        return w == ans
    p = _pos(pred, ans)
    if p is None:
        return False
    for o in others or []:
        q = _pos(pred, o)
        if q is not None and q < p and o.lower() != ans.lower():
            return False  # memory answer mentioned first
    return True


@torch.no_grad()
def generate(model, tok, prompts, bs=16, max_new_tokens=12, contexts=None):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        kw = {}
        if contexts is not None:
            from transformers import LogitsProcessorList
            from .grounded import GroundedQuoteProcessor
            kw["logits_processor"] = LogitsProcessorList(
                [GroundedQuoteProcessor(tok, [contexts[i] for i in idx], enc["input_ids"].shape[1])])
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.pad_token_id, **kw)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def evaluate_items(model, tok, items, chat=True, bs=16, max_new_tokens=None, style="direct",
                   grounded=False, verify=False):
    prompts = [build_prompt(tok, it, chat, style) for it in items]
    mnt = max_new_tokens or (200 if style in ("cot", "trace") else 16)
    ctxs = [it["context"] for it in items] if grounded else None
    raws = generate(model, tok, prompts, bs=bs, max_new_tokens=mnt, contexts=ctxs)
    recs = []
    for it, r in zip(items, raws):
        fin = extract_final(r) if style in ("cot", "trace") else r
        if verify:
            from .grounded import verify_answer
            fin = verify_answer(fin, it["context"])
        rec = {"id": it["id"], "task": it["task"], "variant": it["variant"],
               "hops": it["hops"], "raw": r, "label": classify(fin, it)}
        if style == "trace":
            q = quoted_facts(r)
            rec["n_quoted"] = len(q)
            rec["n_halluc"] = sum(not _in_context(s, it["context"]) for s in q)
        recs.append(rec)
    return recs


def quoted_facts(raw):
    """Sentences listed after 'Facts used:' (up to Missing/So/Compute/Answer)."""
    m = re.search(r"facts used:(.*?)(missing:|compute:|answer:|\bso\b|$)", raw, flags=re.I | re.S)
    if not m:
        return []
    body = m.group(1).strip()
    if body.lower().startswith("none"):
        return []
    return [s.strip() for s in re.split(r"(?<=\.)\s+", body) if len(s.strip()) > 3]


def _canon(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _in_context(sent, ctx):
    return _canon(sent) in _canon(ctx)


def summarize(recs):
    by = defaultdict(lambda: defaultdict(int))
    for r in recs:
        for key in [(r["task"], r["variant"]), ("ALL", r["variant"])]:
            by[key][r["label"]] += 1
            by[key]["n"] += 1
    table = {}
    for (t, v), c in by.items():
        n = c["n"]
        table[f"{t}/{v}"] = {k: round(c[k] / n, 3) for k in ("correct", "unknown", "memory", "other")} | {"n": n}

    def g(v, k="correct", t="ALL"):
        return table.get(f"{t}/{v}", {}).get(k, float("nan"))

    head = {
        "acc_F": g("F"), "acc_CF": g("CF"), "acc_N": g("N"),
        "ctx_acc": round((g("F") + g("CF") + g("N")) / 3, 3),
        "cf_memory_rate": g("CF", "memory"),
        "abstain_MISS_N": g("MISS_N"), "abstain_MISS_F": g("MISS_F"),
        "fill_from_memory_MISS_F": g("MISS_F", "memory"),
        "false_abstain": round((g("F", "unknown") + g("CF", "unknown") + g("N", "unknown")) / 3, 3),
        "closed_abstain": g("CLOSED"), "closed_memory": g("CLOSED", "memory"),
    }
    # discrimination: answer when answerable (N), abstain when not (MISS_N); paired by construction
    head["abstain_balanced_acc_N"] = round((g("MISS_N") + (1 - g("N", "unknown"))) / 2, 3)
    if recs and "n_quoted" in recs[0]:
        for v in ("F", "CF", "MISS_F", "MISS_N", "CLOSED"):
            rs = [r for r in recs if r["variant"] == v]
            nq = sum(r["n_quoted"] for r in rs)
            head[f"halluc_premise_rate_{v}"] = round(sum(r["n_halluc"] for r in rs) / max(nq, 1), 3)
    head["abstain_balanced_acc_all"] = round((g("MISS_N") + g("MISS_F")) / 4 + (1 - head["false_abstain"]) / 2, 3)
    return head, table


# ----------------------------------------------------------------------- latent probe
def _probe_sets(seed=0):
    rng = random.Random(seed)
    sets = []
    caps = list(Fx.CAPITALS.values())
    for k, c in Fx.CAPITALS.items():
        kk = "the " + k if k in ("United States", "Netherlands", "Philippines", "Czech Republic") else k
        cands = [c] + rng.sample([x for x in caps if x != c], 9)
        sets.append(("capital", f"The capital of {kk} is", cands))
    countries = sorted(set(Fx.CITY_COUNTRY.values()))
    for city, k in Fx.CITY_COUNTRY.items():
        cands = [k] + rng.sample([x for x in countries if x != k], 9)
        sets.append(("city_country", f"{city} is a city in the country of", cands))
    classes = list(Fx.CLASS_PROPS)
    for a, c in Fx.ANIMAL_CLASS.items():
        cands = [c] + [x for x in classes if x != c]
        art = "An" if a[0] in "aeiou" else "A"
        sets.append(("animal_class", f"{art} {a} is a type of", cands))
    return sets


@torch.no_grad()
def latent_probe(model, tok, seed=0):
    """Closed-book MC: is the true fact the most likely continuation among distractors?
    Measures knowledge stored in weights independent of whether the model *says* it."""
    res = defaultdict(list)
    for kind, prompt, cands in _probe_sets(seed):
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        seqs = [p_ids + tok(" " + c, add_special_tokens=False).input_ids for c in cands]
        L = max(len(s) for s in seqs)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs])
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs])
        logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits.float().cpu()
        lp = torch.log_softmax(logits[:, :-1], -1)
        scores = []
        for j, s in enumerate(seqs):
            tgt = s[len(p_ids):]
            pos = range(len(p_ids) - 1, len(s) - 1)
            scores.append(sum(lp[j, q, t].item() for q, t in zip(pos, tgt)))
        res[kind].append(int(max(range(len(cands)), key=lambda i: scores[i]) == 0))
    out = {k: round(sum(v) / len(v), 3) for k, v in res.items()}
    out["chance"] = {"capital": 0.1, "city_country": 0.1, "animal_class": 0.2}
    return out


def run_model(name_or_model, tok=None, items=None, chat=True, bs=16, dtype=torch.bfloat16,
              probe=True, tag=None, style="direct"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    if isinstance(name_or_model, str):
        tok = AutoTokenizer.from_pretrained(name_or_model)
        model = AutoModelForCausalLM.from_pretrained(name_or_model, dtype=dtype).to(DEVICE).eval()
    else:
        model = name_or_model.eval()
    recs = evaluate_items(model, tok, items, chat=chat, bs=bs, style=style)
    head, table = summarize(recs)
    out = {"model": tag or (name_or_model if isinstance(name_or_model, str) else "model"),
           "style": style, "headline": head, "table": table}
    if probe:
        out["latent"] = latent_probe(model, tok)
    out["seconds"] = round(time.time() - t0, 1)
    return out, recs
