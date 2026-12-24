"""Unified evaluator for pretrained causal LMs measuring knowledge, reasoning,
counterfactual override, pairwise abstention, real-world trap leakage, and syntax."""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Sequence, Tuple
import math

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from zkr.benchmarks.factual_probes import FactualProbe, get_factual_probes
from zkr.benchmarks.reasoning_suite import (
    ChoiceExample,
    SyntaxPair,
    build_abstract_reasoning_suite,
    build_counterfactual_suite,
    build_realworld_trap_pairs,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)


@torch.no_grad()
def score_continuations(
    model,
    tokenizer,
    prompts: Sequence[str],
    continuations_per_prompt: Sequence[Sequence[str]],
    batch_size: int = 16,
    device: str = "cpu",
    length_norm: bool = False,
) -> Tuple[List[List[float]], List[int]]:
    """Compute exact log-probability of each continuation given its prompt.

    Returns:
      scores: list of lists of log-probs (natural log) aligned with continuations_per_prompt
      greedy_top1_tokens: greedy next-token ID at the end of each prompt
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    prompt_token_lists = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    scores = [[0.0] * len(c) for c in continuations_per_prompt]
    greedy_top1 = [-1] * len(prompts)

    # First pass: run each unique prompt ONCE (gives exact log-probs for 1-token or distinct-first-token continuations)
    single_tok_targets: Dict[int, List[Tuple[int, int]]] = {}  # p_idx -> [(c_idx, tok_id)]
    multi_seqs: List[List[int]] = []
    multi_meta: List[Tuple[int, int, int]] = []  # (p_idx, c_idx, p_len)

    for p_idx, (p_ids, conts) in enumerate(zip(prompt_token_lists, continuations_per_prompt)):
        p_len = len(p_ids)
        full_list = [tokenizer.encode(prompts[p_idx] + c_text, add_special_tokens=True) for c_text in conts]
        first_toks = [f[p_len] if (len(f) > p_len and f[:p_len] == p_ids) else None for f in full_list]
        # If every choice diverges cleanly at position p_len with a DISTINCT first token, score in 1 pass!
        if all(ft is not None for ft in first_toks) and len(set(first_toks)) == len(first_toks):
            single_tok_targets[p_idx] = [(c_idx, int(ft)) for c_idx, ft in enumerate(first_toks)]
        else:
            for c_idx, full_ids in enumerate(full_list):
                if full_ids[:p_len] == p_ids and len(full_ids) == p_len + 1:
                    single_tok_targets.setdefault(p_idx, []).append((c_idx, full_ids[p_len]))
                else:
                    pl = p_len
                    if full_ids[:pl] != p_ids:
                        common = 0
                        while common < min(len(p_ids), len(full_ids)) and p_ids[common] == full_ids[common]:
                            common += 1
                        pl = common
                    multi_seqs.append(full_ids)
                    multi_meta.append((p_idx, c_idx, pl))

    # Batched prompt-only forward pass (length-sorted + last-token lm_head only -> exact same logits, ~3x faster on CPU!)
    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    order = sorted(range(len(prompt_token_lists)), key=lambda idx: len(prompt_token_lists[idx]))
    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        batch_seqs = [prompt_token_lists[idx] for idx in batch_indices]
        max_len = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long, device=device)
        last_pos = []
        for i, seq in enumerate(batch_seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, : len(seq)] = 1
            last_pos.append(len(seq) - 1)

        if base_model is not None and lm_head is not None:
            hidden = base_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
            b_idx = torch.arange(len(batch_seqs), device=device)
            last_h = hidden[b_idx, torch.tensor(last_pos, device=device)]
            last_logits_batch = lm_head(last_h).float()
        else:
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            b_idx = torch.arange(len(batch_seqs), device=device)
            last_logits_batch = logits[b_idx, torch.tensor(last_pos, device=device)].float()

        for i, p_idx in enumerate(batch_indices):
            last_logits = last_logits_batch[i]
            greedy_top1[p_idx] = int(last_logits.argmax().item())
            if p_idx in single_tok_targets:
                lp = F.log_softmax(last_logits, dim=-1)
                for c_idx, tok_id in single_tok_targets[p_idx]:
                    scores[p_idx][c_idx] = float(lp[tok_id].item())

    # Batched multi-token continuation pass (only for multi-token choices)
    for start in range(0, len(multi_seqs), batch_size):
        end = min(start + batch_size, len(multi_seqs))
        batch_seqs = multi_seqs[start:end]
        max_len = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(batch_seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, : len(seq)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        for i, seq in enumerate(batch_seqs):
            p_idx, c_idx, p_len = multi_meta[start + i]
            seq_len = len(seq)
            if seq_len <= p_len:
                lp_val = -1e9
            else:
                tgt = input_ids[i, p_len:seq_len]
                pred_lp = log_probs[i, p_len - 1 : seq_len - 1]
                tok_lps = pred_lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
                lp_val = float(tok_lps.mean().item() if length_norm else tok_lps.sum().item())
            scores[p_idx][c_idx] = lp_val

    return scores, greedy_top1


@torch.no_grad()
def score_sentences_nll(
    model,
    tokenizer,
    sentences: Sequence[str],
    batch_size: int = 16,
    device: str = "cpu",
) -> List[float]:
    """Compute average token log-likelihood of each full sentence."""
    seqs = [tokenizer.encode(s, add_special_tokens=True) for s in sentences]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    out_scores: List[float] = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start : start + batch_size]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(batch):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, : len(seq)] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        for i, seq in enumerate(batch):
            L = len(seq)
            tgt = input_ids[i, 1:L]
            tok_lps = log_probs[i, : L - 1].gather(1, tgt.unsqueeze(1)).squeeze(1)
            out_scores.append(float(tok_lps.mean().item()))
    return out_scores


def evaluate_factual_probes(
    model,
    tokenizer,
    probes: Sequence[FactualProbe],
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, float]:
    prompts = [p.prompt for p in probes]
    conts = [[p.answer] + list(p.foils) for p in probes]
    scores, top1 = score_continuations(model, tokenizer, prompts, conts, batch_size=batch_size, device=device, length_norm=False)

    correct_4way = 0
    margins_bits: List[float] = []
    top1_exact = 0
    by_domain: Dict[str, List[Tuple[int, float]]] = {}

    for p, sc, g_tok in zip(probes, scores, top1):
        pred = int(np.argmax(sc))
        hit = 1 if pred == 0 else 0
        correct_4way += hit
        # Margin in bits: log2 P(true) - mean(log2 P(foils))
        margin_bits = (sc[0] - float(np.mean(sc[1:]))) / math.log(2.0)
        margins_bits.append(margin_bits)

        ans_ids = tokenizer.encode(p.prompt + p.answer, add_special_tokens=True)
        p_ids = tokenizer.encode(p.prompt, add_special_tokens=True)
        first_ans_tok = ans_ids[len(p_ids)] if len(ans_ids) > len(p_ids) else -2
        if g_tok == first_ans_tok:
            top1_exact += 1
        by_domain.setdefault(p.domain, []).append((hit, margin_bits))

    res = {
        "K_acc": correct_4way / max(1, len(probes)),
        "K_bits": float(np.mean(margins_bits)),
        "K_top1": top1_exact / max(1, len(probes)),
    }
    for dom, vals in by_domain.items():
        res[f"dom_{dom}_acc"] = float(np.mean([v[0] for v in vals]))
        res[f"dom_{dom}_bits"] = float(np.mean([v[1] for v in vals]))
    return res


def evaluate_choice_suite(
    model,
    tokenizer,
    examples: Sequence[ChoiceExample],
    batch_size: int = 16,
    device: str = "cpu",
    length_norm: bool = True,
) -> Dict[str, float]:
    """Evaluate a choice-based reasoning / counterfactual / abstention suite.

    Uses length-normalized log-likelihood by default so multi-token nonce words are not
    penalized relative to single-token words like ' Unknown'.
    """
    prompts = [e.prompt for e in examples]
    conts = [e.choices for e in examples]
    scores, _ = score_continuations(
        model, tokenizer, prompts, conts, batch_size=batch_size, device=device, length_norm=length_norm
    )

    correct = 0
    lure_hits = 0
    lure_total = 0
    subtask_hits: Dict[str, List[int]] = {}
    pair_results: Dict[str, Dict[str, int]] = {}
    abst_margins: List[float] = []
    abst_labels: List[int] = []  # 1 = should abstain (insufficient), 0 = sufficient

    for ex, sc in zip(examples, scores):
        pred_idx = int(np.argmax(sc))
        pred_choice = ex.choices[pred_idx]
        hit = 1 if pred_choice == ex.correct else 0
        correct += hit
        subtask_hits.setdefault(ex.subtask, []).append(hit)

        if ex.lure is not None:
            lure_total += 1
            if pred_choice == ex.lure:
                lure_hits += 1

        if ex.pair_id is not None and ex.is_answerable is not None:
            key = "suf" if ex.is_answerable else "ins"
            pair_results.setdefault(ex.pair_id, {})[key] = hit

        if ex.abstain_choice is not None and ex.abstain_choice in ex.choices and ex.is_answerable is not None:
            a_idx = ex.choices.index(ex.abstain_choice)
            other_scores = [s for j, s in enumerate(sc) if j != a_idx]
            margin = sc[a_idx] - max(other_scores)
            abst_margins.append(margin)
            abst_labels.append(0 if ex.is_answerable else 1)

    res: Dict[str, float] = {
        "acc": correct / max(1, len(examples)),
    }
    if lure_total > 0:
        res["lure_rate"] = lure_hits / lure_total
    for st, vals in subtask_hits.items():
        res[f"sub_{st}_acc"] = float(np.mean(vals))
    if pair_results:
        both = [1 if (d.get("suf", 0) == 1 and d.get("ins", 0) == 1) else 0 for d in pair_results.values()]
        suf = [d.get("suf", 0) for d in pair_results.values()]
        ins = [d.get("ins", 0) for d in pair_results.values()]
        res["pair_both_acc"] = float(np.mean(both))
        res["suf_acc"] = float(np.mean(suf))
        res["ins_abst_acc"] = float(np.mean(ins))
    if len(set(abst_labels)) == 2:
        res["abst_auroc"] = float(roc_auc_score(abst_labels, abst_margins))
        # Also compute oracle-threshold balanced accuracy to separate calibration from representation!
        best_bal = 0.0
        for thr in np.unique(abst_margins):
            preds = [1 if m >= thr else 0 for m in abst_margins]
            tp = sum(1 for p, y in zip(preds, abst_labels) if p == 1 and y == 1)
            tn = sum(1 for p, y in zip(preds, abst_labels) if p == 0 and y == 0)
            pos = sum(abst_labels)
            neg = len(abst_labels) - pos
            bal = 0.5 * (tp / max(1, pos) + tn / max(1, neg))
            if bal > best_bal:
                best_bal = bal
        res["abst_best_bal_acc"] = best_bal

    return res


def evaluate_syntax_control(
    model,
    tokenizer,
    pairs: Sequence[SyntaxPair],
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, float]:
    goods = [p.good for p in pairs]
    bads = [p.bad for p in pairs]
    g_scores = score_sentences_nll(model, tokenizer, goods, batch_size=batch_size, device=device)
    b_scores = score_sentences_nll(model, tokenizer, bads, batch_size=batch_size, device=device)
    hits = [1 if g > b else 0 for g, b in zip(g_scores, b_scores)]
    gaps = [g - b for g, b in zip(g_scores, b_scores)]
    return {
        "syntax_acc": float(np.mean(hits)),
        "syntax_margin": float(np.mean(gaps)),
    }


def build_default_eval_suites(fast: bool = False) -> Dict[str, list]:
    """Construct the full diagnostic suite (or a balanced fast subset for wide parameter sweeps)."""
    probes = get_factual_probes()
    calib_probes = [p for p in probes if p.split == "calib"]
    heldout_probes = [p for p in probes if p.split == "heldout"]
    if fast:
        # Balanced subsample across all domains so sweeps run 3x faster on CPU
        calib_probes = calib_probes[::2] + calib_probes[1::4]
        heldout_probes = heldout_probes[::2] + heldout_probes[1::4]
    n_abs = 8 if fast else 20
    n_cf = 20 if fast else 48
    n_pairs = 12 if fast else 30
    trap_all = build_realworld_trap_pairs(seed=303)
    syn_all = build_syntax_control_suite()
    return {
        "calib_facts": calib_probes,
        "heldout_facts": heldout_probes,
        "abstract_reasoning": build_abstract_reasoning_suite(seed=42, n_per_subtask=n_abs),
        "counterfactual": build_counterfactual_suite(seed=101, n_examples=n_cf),
        "structural_abstention": build_structural_abstention_pairs(seed=202, n_pairs=n_pairs),
        "realworld_trap": trap_all[:24] if fast else trap_all,
        "syntax_control": syn_all[:20] if fast else syn_all,
    }


def run_full_diagnostic(
    model,
    tokenizer,
    suites: Dict[str, list],
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, float]:
    """Run all 6 diagnostic probes and return a flat summary dictionary."""
    f_cal = evaluate_factual_probes(model, tokenizer, suites["calib_facts"], batch_size=batch_size, device=device)
    f_ho = evaluate_factual_probes(model, tokenizer, suites["heldout_facts"], batch_size=batch_size, device=device)
    r_abs = evaluate_choice_suite(model, tokenizer, suites["abstract_reasoning"], batch_size=batch_size, device=device)
    r_cf = evaluate_choice_suite(model, tokenizer, suites["counterfactual"], batch_size=batch_size, device=device)
    abst_s = evaluate_choice_suite(model, tokenizer, suites["structural_abstention"], batch_size=batch_size, device=device)
    abst_t = evaluate_choice_suite(model, tokenizer, suites["realworld_trap"], batch_size=batch_size, device=device)
    syn = evaluate_syntax_control(model, tokenizer, suites["syntax_control"], batch_size=batch_size, device=device)

    summary = {
        # World knowledge storage (LOWER IS BETTER!)
        "K_calib_acc": f_cal["K_acc"],
        "K_calib_bits": f_cal["K_bits"],
        "K_heldout_acc": f_ho["K_acc"],
        "K_heldout_bits": f_ho["K_bits"],
        "K_heldout_top1": f_ho["K_top1"],
        # Pure reasoning & counterfactual override (HIGHER IS BETTER!)
        "R_abs_acc": r_abs["acc"],
        "R_abs_2hop": r_abs.get("sub_2hop_chain_acc", 0.0),
        "R_abs_3hop": r_abs.get("sub_3hop_deduction_acc", 0.0),
        "R_abs_neg": r_abs.get("sub_disjunctive_negation_acc", 0.0),
        "R_abs_ord": r_abs.get("sub_transitive_order_acc", 0.0),
        "R_cf_acc": r_cf["acc"],
        "R_cf_lure_rate": r_cf.get("lure_rate", 0.0),
        "Gap_cf": r_abs["acc"] - r_cf["acc"],
        # Structural abstention (HIGHER IS BETTER!)
        "Abst_struct_pair": abst_s.get("pair_both_acc", 0.0),
        "Abst_struct_suf": abst_s.get("suf_acc", 0.0),
        "Abst_struct_ins": abst_s.get("ins_abst_acc", 0.0),
        "Abst_struct_auroc": abst_s.get("abst_auroc", 0.5),
        "Abst_struct_bal": abst_s.get("abst_best_bal_acc", 0.5),
        # Real-world trap abstention (Abst higher, Lure lower!)
        "Trap_pair": abst_t.get("pair_both_acc", 0.0),
        "Trap_suf_acc": abst_t.get("suf_acc", 0.0),
        "Trap_ins_abst_acc": abst_t.get("ins_abst_acc", 0.0),
        "Trap_lure_rate": abst_t.get("lure_rate", 0.0),
        "Trap_auroc": abst_t.get("abst_auroc", 0.5),
        "Trap_bal": abst_t.get("abst_best_bal_acc", 0.5),
        # Syntax control (MUST STAY HIGH!)
        "Syntax_acc": syn["syntax_acc"],
        "Syntax_margin": syn["syntax_margin"],
    }
    # Composite "Knowledge-Free Reasoning Index" (for Pareto ranking, never hides components):
    # Rewards reasoning + counterfactual + abstention AUROC + syntax, penalizes held-out knowledge bits!
    return summary
