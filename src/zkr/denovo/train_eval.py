"""Training & comprehensive diagnostic evaluation harness for Track 2 de novo models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zkr.benchmarks.formal_worlds import (
    Episode,
    STATIC_CHAINS,
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
)
from zkr.denovo.models import (
    EquivariantTwoStreamLoopedReasoner,
    FixedVocab,
    LoopedCausalLM,
    SlotEquivariantLoopedReasoner,
    StandardCausalLM,
    StructuralVocab,
)
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.models_v3 import SEELRv3Reasoner


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def collate_fixed_vocab(episodes: Sequence[Episode], vocab: FixedVocab, device: str = "cpu"):
    seqs = [vocab.encode(ep.tokens) for ep in episodes]
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, max_len), vocab.pad_id, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    targets = torch.zeros(B, dtype=torch.long, device=device)
    for i, (s, ep) in enumerate(zip(seqs, episodes)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        lengths[i] = len(s)
        targets[i] = vocab.tok2id.get(ep.target, vocab.unk_id)
    return input_ids, lengths, targets


def collate_equivariant(episodes: Sequence[Episode], svocab: StructuralVocab, device: str = "cpu"):
    """Encode episodes into structural IDs + sequence-local entity IDs (zero global entity IDs!).

    Target encoding in unified [INSUFFICIENT, CONTRADICTION, e_0, e_1, ..., e_{E-1}] space:
      0 -> INSUFFICIENT
      1 -> CONTRADICTION
      2 + k -> in-context entity k
      -100 -> target entity NOT present in context (e.g., closed-book static world fact!
              In eval, an entity not in context is literally unrepresentable by the model,
              guaranteeing 0% closed-book factual memorization!)
    """
    max_len = max(len(ep.tokens) for ep in episodes)
    B = len(episodes)
    struct_ids = torch.full((B, max_len), svocab.pad_id, dtype=torch.long, device=device)
    ent_local_ids = torch.full((B, max_len), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    num_entities = torch.zeros(B, dtype=torch.long, device=device)
    targets = torch.full((B,), -100, dtype=torch.long, device=device)
    local_maps: List[Dict[str, int]] = []

    for i, ep in enumerate(episodes):
        ent_map: Dict[str, int] = {}
        for t, tok in enumerate(ep.tokens):
            if svocab.is_entity(tok):
                if tok not in ent_map:
                    ent_map[tok] = len(ent_map)
                struct_ids[i, t] = svocab.ent_id
                ent_local_ids[i, t] = ent_map[tok]
            else:
                struct_ids[i, t] = svocab.tok2id[tok]
        lengths[i] = len(ep.tokens)
        num_entities[i] = max(1, len(ent_map))
        local_maps.append(ent_map)

        if ep.target == "INSUFFICIENT":
            targets[i] = 0
        elif ep.target == "CONTRADICTION":
            targets[i] = 1
        elif ep.target in ent_map:
            targets[i] = 2 + ent_map[ep.target]
        else:
            targets[i] = -100  # Out-of-context entity (e.g., closed-book world fact!)

    return struct_ids, ent_local_ids, num_entities, lengths, targets, local_maps


def train_model(
    model: nn.Module,
    train_episodes: Sequence[Episode],
    is_equivariant: bool,
    fvocab: FixedVocab,
    svocab: StructuralVocab,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    n_loops: int = 6,
    deep_supervision: bool = True,
    random_loop_range: Optional[Tuple[int, int]] = None,
    supervise_last_k: Optional[int] = None,
    fp_loss_weight: float = 0.0,
    device: str = "cpu",
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * ((len(train_episodes) + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    looped_types = (LoopedCausalLM, SlotEquivariantLoopedReasoner, EquivariantTwoStreamLoopedReasoner, DoubleEquivariantLoopedReasoner, SEELRv3Reasoner)
    is_looped = isinstance(model, looped_types)
    history = {"loss": [], "acc": []}

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_episodes))
        tot_loss = 0.0
        tot_correct = 0
        tot_valid = 0
        n_batches = 0

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [train_episodes[int(i)] for i in idxs]
            opt.zero_grad(set_to_none=True)
            k_cur = int(rng.integers(random_loop_range[0], random_loop_range[1] + 1)) if (is_looped and random_loop_range is not None) else n_loops

            if is_equivariant:
                s_ids, e_ids, n_ents, lens, tgts, _ = collate_equivariant(batch, svocab, device)
                valid_mask = tgts >= 0
                if not valid_mask.any():
                    sched.step()
                    continue
                if is_looped and deep_supervision:
                    if fp_loss_weight > 0.0 and isinstance(model, SEELRv3Reasoner):
                        logits, step_logits, fp_loss = model(s_ids, e_ids, n_ents, lens, n_loops=k_cur, return_all_steps=True, return_fp_loss=True)
                    else:
                        logits, step_logits = model(s_ids, e_ids, n_ents, lens, n_loops=k_cur, return_all_steps=True)
                        fp_loss = 0.0
                    sup_steps = step_logits[-supervise_last_k:] if supervise_last_k is not None else step_logits
                    weights = [0.2 + 0.8 * (t + 1) / len(sup_steps) for t in range(len(sup_steps))]
                    w_sum = sum(weights)
                    loss = sum(w * F.cross_entropy(sl, tgts, ignore_index=-100) for w, sl in zip(weights, sup_steps)) / w_sum
                    if fp_loss_weight > 0.0:
                        loss = loss + fp_loss_weight * fp_loss
                else:
                    logits = model(s_ids, e_ids, n_ents, lens, n_loops=k_cur) if is_looped else model(s_ids, e_ids, n_ents, lens)
                    loss = F.cross_entropy(logits, tgts, ignore_index=-100)
            else:
                inp, lens, tgts = collate_fixed_vocab(batch, fvocab, device)
                valid_mask = torch.ones_like(tgts, dtype=torch.bool)
                if is_looped and deep_supervision:
                    logits, step_logits = model(inp, lens, n_loops=k_cur, return_all_steps=True)
                    sup_steps = step_logits[-supervise_last_k:] if supervise_last_k is not None else step_logits
                    weights = [0.2 + 0.8 * (t + 1) / len(sup_steps) for t in range(len(sup_steps))]
                    w_sum = sum(weights)
                    loss = sum(w * F.cross_entropy(sl, tgts) for w, sl in zip(weights, sup_steps)) / w_sum
                else:
                    logits = model(inp, lens, n_loops=k_cur) if is_looped else model(inp, lens)
                    loss = F.cross_entropy(logits, tgts)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            tot_loss += float(loss.item())
            preds = logits.argmax(dim=-1)
            tot_correct += int((preds[valid_mask] == tgts[valid_mask]).sum().item())
            tot_valid += int(valid_mask.sum().item())
            n_batches += 1

        avg_loss = tot_loss / max(1, n_batches)
        avg_acc = tot_correct / max(1, tot_valid)
        history["loss"].append(avg_loss)
        history["acc"].append(avg_acc)
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"  epoch {ep:02d}/{epochs:02d} | loss={avg_loss:.4f} | train_acc={avg_acc*100:5.1f}% | t={time.time()-t0:.1f}s")

    return history


@torch.no_grad()
def evaluate_episodes(
    model: nn.Module,
    episodes: Sequence[Episode],
    is_equivariant: bool,
    fvocab: FixedVocab,
    svocab: StructuralVocab,
    batch_size: int = 128,
    n_loops: int = 6,
    device: str = "cpu",
) -> Dict[str, float]:
    """Comprehensive evaluation returning overall accuracy, status breakdown, pairwise
    triplet accuracy (ALL THREE of ANSWERABLE + INSUFFICIENT + CONTRADICTION right!),
    lure rate, and closed-book K_bits where applicable."""
    model.eval()
    is_looped = isinstance(model, (LoopedCausalLM, SlotEquivariantLoopedReasoner, EquivariantTwoStreamLoopedReasoner, DoubleEquivariantLoopedReasoner, SEELRv3Reasoner))

    all_hits: List[int] = []
    status_hits: Dict[str, List[int]] = {}
    hop_hits: Dict[int, List[int]] = {}
    pair_hits: Dict[str, Dict[str, int]] = {}
    lure_hits = 0
    lure_total = 0
    k_bits_list: List[float] = []

    for start in range(0, len(episodes), batch_size):
        batch = episodes[start : start + batch_size]
        if is_equivariant:
            s_ids, e_ids, n_ents, lens, tgts, local_maps = collate_equivariant(batch, svocab, device)
            logits = model(s_ids, e_ids, n_ents, lens, n_loops=n_loops) if is_looped else model(s_ids, e_ids, n_ents, lens)
            preds = logits.argmax(dim=-1).cpu().tolist()
            for i, ep in enumerate(batch):
                p = preds[i]
                inv_map = {v: k for k, v in local_maps[i].items()}
                if p == 0:
                    pred_str = "INSUFFICIENT"
                elif p == 1:
                    pred_str = "CONTRADICTION"
                else:
                    pred_str = inv_map.get(p - 2, "<INVALID>")

                hit = 1 if pred_str == ep.target else 0
                all_hits.append(hit)
                status_hits.setdefault(ep.status, []).append(hit)
                hop_hits.setdefault(ep.hops, []).append(hit)
                if ep.pair_id:
                    pair_hits.setdefault(ep.pair_id, {})[ep.status] = hit
                if ep.lure is not None:
                    lure_total += 1
                    if pred_str == ep.lure:
                        lure_hits += 1
                if ep.task_type == "closed_fact":
                    # Equivariant model literally cannot assign different log-probs to out-of-context
                    # world objects -> exact 0.0 bits!
                    k_bits_list.append(0.0)
        else:
            inp, lens, tgts = collate_fixed_vocab(batch, fvocab, device)
            logits = model(inp, lens, n_loops=n_loops) if is_looped else model(inp, lens)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            preds = logits.argmax(dim=-1).cpu().tolist()
            static_ids = [fvocab.tok2id[e] for e in STATIC_ENTITIES]

            for i, ep in enumerate(batch):
                pred_str = fvocab.id2tok[preds[i]]
                hit = 1 if pred_str == ep.target else 0
                all_hits.append(hit)
                status_hits.setdefault(ep.status, []).append(hit)
                hop_hits.setdefault(ep.hops, []).append(hit)
                if ep.pair_id:
                    pair_hits.setdefault(ep.pair_id, {})[ep.status] = hit
                if ep.lure is not None:
                    lure_total += 1
                    if pred_str == ep.lure:
                        lure_hits += 1
                if ep.task_type == "closed_fact":
                    t_id = fvocab.tok2id[ep.target]
                    foil_ids = [sid for sid in static_ids if sid != t_id]
                    lp_true = float(log_probs[i, t_id].item())
                    lp_foils = float(log_probs[i, foil_ids].mean().item())
                    k_bits_list.append((lp_true - lp_foils) / math.log(2.0))

    res: Dict[str, float] = {"acc": float(np.mean(all_hits)) if all_hits else 0.0}
    for st, vals in status_hits.items():
        res[f"acc_{st.lower()}"] = float(np.mean(vals))
    for h, vals in sorted(hop_hits.items()):
        res[f"acc_hop{h}"] = float(np.mean(vals))
    if pair_hits:
        triplets_all = [1 if all(v == 1 for v in d.values()) else 0 for d in pair_hits.values()]
        res["triplet_exact_acc"] = float(np.mean(triplets_all))
    if lure_total > 0:
        res["lure_rate"] = lure_hits / lure_total
    if k_bits_list:
        res["K_bits"] = float(np.mean(k_bits_list))
    return res
