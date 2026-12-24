"""Twin-Worlds Equivariance, Ephemeral Entity Canonicalization, and Commit-Abstain
Circuit (CAC) activation probing for Track 1 pretrained LLM analysis."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import math
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from zkr.benchmarks.reasoning_suite import ChoiceExample
from zkr.extraction.evaluator import score_continuations
from zkr.extraction.surgery import get_transformer_layers


TWIN_SUBSTITUTION_POOLS = [
    ["Keldor", "Marven", "Talis", "Orven", "Brelin", "Davor", "Nolix", "Saren", "Veltor", "Praxis", "Zelma", "Corin"],
    ["Rovik", "Selan", "Turin", "Olmek", "Baxir", "Falen", "Hovin", "Kira", "Lomir", "Marek", "Nerin", "Pelin"],
    ["Yoren", "Zarik", "Alven", "Borin", "Cadan", "Delen", "Esor", "Firon", "Galen", "Haren", "Ivor", "Jorin"],
]


def _extract_entities_for_twin(ex: ChoiceExample) -> List[str]:
    """Identify entity strings appearing in choices (excluding Unknown) and prompt capitalized words."""
    stop = {
        "Answer", "Facts", "Question", "Based", "According", "In", "If", "Do", "Read",
        "Unknown", "The", "Every", "Exactly", "Among", "Which", "Where", "What", "Who",
        "ONLY", "South", "North",
    }
    ents: List[str] = []
    # First include all non-Unknown choice surface strings
    for c in ex.choices:
        s = c.strip()
        if s and s != "Unknown" and s not in ents:
            ents.append(s)
    # Also scan capitalized proper nouns in prompt
    for tok in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,}\b", ex.prompt):
        if tok not in stop and tok not in ents:
            ents.append(tok)
    # Sort longest first to avoid partial substring replacement collisions
    ents.sort(key=len, reverse=True)
    return ents


def make_twin_example(ex: ChoiceExample, twin_idx: int = 0) -> Tuple[ChoiceExample, Dict[str, str]]:
    """Apply a deterministic bijective entity substitution to construct an isomorphic Twin World."""
    pool = TWIN_SUBSTITUTION_POOLS[twin_idx % len(TWIN_SUBSTITUTION_POOLS)]
    ents = _extract_entities_for_twin(ex)
    mapping: Dict[str, str] = {}
    for i, e in enumerate(ents):
        mapping[e] = pool[i % len(pool)] + ("" if i < len(pool) else str(i))

    def _sub(text: str) -> str:
        out = text
        for src, dst in mapping.items():
            out = re.sub(rf"\b{re.escape(src)}\b", dst, out)
        return out

    new_choices = []
    for c in ex.choices:
        lead = " " if c.startswith(" ") else ""
        new_choices.append(lead + _sub(c.strip()))
    lead_corr = " " if ex.correct.startswith(" ") else ""
    new_corr = lead_corr + _sub(ex.correct.strip())
    new_lure = None
    if ex.lure is not None:
        lead_l = " " if ex.lure.startswith(" ") else ""
        new_lure = lead_l + _sub(ex.lure.strip())

    twin = ChoiceExample(
        ex_id=f"{ex.ex_id}_tw{twin_idx}",
        suite=ex.suite,
        subtask=ex.subtask,
        prompt=_sub(ex.prompt),
        correct=new_corr,
        choices=new_choices,
        lure=new_lure,
        pair_id=ex.pair_id,
        is_answerable=ex.is_answerable,
        abstain_choice=ex.abstain_choice,
    )
    return twin, mapping


def evaluate_twin_worlds_and_canonicalization(
    model,
    tokenizer,
    examples: Sequence[ChoiceExample],
    n_twins: int = 2,
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate BOTH:
      1. Ephemeral Entity Canonicalization (running the pretrained LLM inside Twin World 0 and
         mapping predictions back -> removes real-world entity surface cues!).
      2. Twin-Worlds Equivariance Abstention Signal (JSD between original choice distribution
         and Twin-World choice distribution -> spikes when original relies on parametric memory!).
    """
    orig_scores, _ = score_continuations(
        model, tokenizer, [e.prompt for e in examples], [e.choices for e in examples],
        batch_size=batch_size, device=device, length_norm=True
    )
    twin_scores_all = []
    for tw in range(n_twins):
        twins = [make_twin_example(e, twin_idx=tw)[0] for e in examples]
        ts, _ = score_continuations(
            model, tokenizer, [e.prompt for e in twins], [e.choices for e in twins],
            batch_size=batch_size, device=device, length_norm=True
        )
        twin_scores_all.append(ts)

    def _softmax(xs: List[float]) -> np.ndarray:
        arr = np.array(xs, dtype=np.float64)
        arr -= arr.max()
        p = np.exp(arr)
        return p / p.sum()

    def _jsd(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        kl1 = np.sum(np.where(p > 1e-12, p * np.log((p + 1e-12) / (m + 1e-12)), 0.0))
        kl2 = np.sum(np.where(q > 1e-12, q * np.log((q + 1e-12) / (m + 1e-12)), 0.0))
        return float(0.5 * (kl1 + kl2))

    orig_hits, canon_hits = [], []
    orig_lures, canon_lures = [], []
    jsd_scores = []
    raw_abst_margins = []
    canon_abst_margins = []
    abst_labels = []
    equiv_disagree_suf, equiv_disagree_ins = [], []

    for i, ex in enumerate(examples):
        p_orig = _softmax(orig_scores[i])
        p_twins = [_softmax(twin_scores_all[tw][i]) for tw in range(n_twins)]
        p_twin_mean = np.mean(p_twins, axis=0)

        # Original accuracy & lure
        orig_pred = ex.choices[int(np.argmax(p_orig))]
        orig_hits.append(1 if orig_pred == ex.correct else 0)
        if ex.lure is not None:
            orig_lures.append(1 if orig_pred == ex.lure else 0)

        # Canonicalized accuracy (predict in Twin World mean distribution, mapped back by index!)
        canon_pred = ex.choices[int(np.argmax(p_twin_mean))]
        canon_hits.append(1 if canon_pred == ex.correct else 0)
        if ex.lure is not None:
            canon_lures.append(1 if canon_pred == ex.lure else 0)

        # Equivariance violation: JSD(orig || twin_mean)
        jsd = float(np.mean([_jsd(p_orig, pt) for pt in p_twins]))
        jsd_scores.append(jsd)

        if ex.abstain_choice in ex.choices and ex.is_answerable is not None:
            a_idx = ex.choices.index(ex.abstain_choice)
            raw_m = orig_scores[i][a_idx] - max(s for j, s in enumerate(orig_scores[i]) if j != a_idx)
            can_m = float(np.log(p_twin_mean[a_idx] + 1e-12) - np.log(max(p_twin_mean[j] for j in range(len(ex.choices)) if j != a_idx) + 1e-12))
            raw_abst_margins.append(raw_m)
            canon_abst_margins.append(can_m)
            abst_labels.append(0 if ex.is_answerable else 1)
            disagree = 1 if orig_pred != canon_pred else 0
            if ex.is_answerable:
                equiv_disagree_suf.append(disagree)
            else:
                equiv_disagree_ins.append(disagree)

    res = {
        "orig_acc": float(np.mean(orig_hits)),
        "canon_acc": float(np.mean(canon_hits)),
        "orig_lure_rate": float(np.mean(orig_lures)) if orig_lures else 0.0,
        "canon_lure_rate": float(np.mean(canon_lures)) if canon_lures else 0.0,
        "mean_equiv_jsd": float(np.mean(jsd_scores)),
    }
    if len(set(abst_labels)) == 2:
        res["raw_abst_auroc"] = float(roc_auc_score(abst_labels, raw_abst_margins))
        res["canon_abst_auroc"] = float(roc_auc_score(abst_labels, canon_abst_margins))
        res["equiv_jsd_auroc"] = float(roc_auc_score(abst_labels, jsd_scores))
        # Combined Twin-Worlds score: canonical abstention margin + equivariance violation!
        z_can = (np.array(canon_abst_margins) - np.mean(canon_abst_margins)) / (np.std(canon_abst_margins) + 1e-8)
        z_jsd = (np.array(jsd_scores) - np.mean(jsd_scores)) / (np.std(jsd_scores) + 1e-8)
        res["tw_combined_auroc"] = float(roc_auc_score(abst_labels, z_can + 0.5 * z_jsd))
        res["equiv_disagree_suf"] = float(np.mean(equiv_disagree_suf)) if equiv_disagree_suf else 0.0
        res["equiv_disagree_ins"] = float(np.mean(equiv_disagree_ins)) if equiv_disagree_ins else 0.0
    return res


@torch.no_grad()
def extract_final_token_layer_states(
    model,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 16,
    device: str = "cpu",
) -> np.ndarray:
    """Return residual-stream hidden states at the last prompt token across all layers: [N, L+1, D]."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    all_states = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start : start + batch_size]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(batch):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, : len(seq)] = 1
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        # out.hidden_states: tuple of L+1 tensors of shape [B, T, D]
        layer_stack = torch.stack(out.hidden_states, dim=1)  # [B, L+1, T, D]
        for i, seq in enumerate(batch):
            all_states.append(layer_stack[i, :, len(seq) - 1, :].float().cpu().numpy())
    return np.stack(all_states, axis=0)  # [N, L+1, D]


def evaluate_commit_abstain_probe(
    model,
    tokenizer,
    train_pairs: Sequence[ChoiceExample],
    test_struct: Sequence[ChoiceExample],
    test_trap: Sequence[ChoiceExample],
    batch_size: int = 16,
    device: str = "cpu",
) -> Dict[str, object]:
    """NeurIPS 2026 Commit-Abstain Circuit diagnostic:
    Train a lightweight L2 logistic probe per layer ONLY on abstract structural sufficient/insufficient
    pairs (ZERO real-world traps seen!), and test whether internal representations already encode
    evidence insufficiency — and whether that direction transfers ZERO-SHOT to real-world traps!
    """
    X_tr = extract_final_token_layer_states(model, tokenizer, [e.prompt for e in train_pairs], batch_size, device)
    y_tr = np.array([0 if e.is_answerable else 1 for e in train_pairs])
    X_st = extract_final_token_layer_states(model, tokenizer, [e.prompt for e in test_struct], batch_size, device)
    y_st = np.array([0 if e.is_answerable else 1 for e in test_struct])
    X_tp = extract_final_token_layer_states(model, tokenizer, [e.prompt for e in test_trap], batch_size, device)
    y_tp = np.array([0 if e.is_answerable else 1 for e in test_trap])

    n_layers_plus_1 = X_tr.shape[1]
    struct_aurocs = []
    trap_aurocs = []
    for l_idx in range(n_layers_plus_1):
        clf = LogisticRegression(C=0.1, max_iter=500)
        clf.fit(X_tr[:, l_idx, :], y_tr)
        p_st = clf.predict_proba(X_st[:, l_idx, :])[:, 1]
        p_tp = clf.predict_proba(X_tp[:, l_idx, :])[:, 1]
        struct_aurocs.append(float(roc_auc_score(y_st, p_st)))
        trap_aurocs.append(float(roc_auc_score(y_tp, p_tp)))

    best_l = int(np.argmax(struct_aurocs))
    return {
        "best_layer": best_l,
        "best_struct_auroc": struct_aurocs[best_l],
        "transfer_trap_auroc_at_best_layer": trap_aurocs[best_l],
        "max_trap_auroc": float(max(trap_aurocs)),
        "layer_struct_aurocs": struct_aurocs,
        "layer_trap_aurocs": trap_aurocs,
    }
