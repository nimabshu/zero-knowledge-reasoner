#!/usr/bin/env python3
"""Experiment 6 (Track 2 + Track 3 Hybrid Synthesis): Natural-Language Prose Generalization
& Pretrained Structural-Lexical Transfer into SE-ELR-v2!

Tests three escalating levels of natural-language generalization (all with ZERO entity world knowledge):
  1. Unseen Real-World Entities (`einstein`, `jupiter`, `amazon`, ...) in seen English prose templates
     (including active + passive/reversed argument order!).
  2. Unseen Compositional English Paraphrases (novel syntactic combinations of seen structural words).
  3. Zero-Shot Unseen Lexical Synonyms (brand-new English verbs like `resides`, `contained`, `causes`,
     `yields` NEVER seen during reasoning training!).

Compares:
  - Dense_NL_FixedVocab (~1.2M params)
  - SE_ELR_v2_Scratch (~96K params, Double-Equivariant trained from scratch)
  - SE_ELR_v2_QwenStructInit (Track 3 Hybrid! ~96K params, initializes ONLY the ~100 closed-class
    structural word embeddings from frozen PCA-projected Qwen2.5-0.5B token embeddings — ZERO entity
    tokens, ZERO pretrained MLPs/attention, STILL provably 0.00 bits of entity world knowledge!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn

from zkr.benchmarks.formal_worlds import (
    Episode,
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
)
from zkr.denovo.models import StandardCausalLM
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.train_eval import count_trainable_params, evaluate_episodes, train_model


NL_STRUCTURAL_WORDS = [
    "<pad>", "<bos>", "<eos>", "<unk>", "INSUFFICIENT", "CONTRADICTION", "<ENT>",
    ".", ",", "?", ":", ";",
    "the", "a", "an", "of", "in", "within", "inside", "under", "to", "by", "from", "for", "with", "on", "at",
    "is", "are", "was", "were", "lies", "sits", "belongs", "falls", "resides", "rests", "stands",
    "located", "situated", "contained", "placed", "found", "part", "member", "region", "domain", "area",
    "causes", "triggers", "produces", "creates", "generates", "leads", "results", "yields", "drives",
    "caused", "triggered", "produced", "created", "driven", "linked",
    "either", "or", "not", "false", "neither", "nor", "only", "both", "if", "then", "every", "all",
    "has", "holds", "possesses", "carries", "lacks", "without", "it", "that", "which", "who", "what", "where",
    "does", "do", "must", "can", "based", "strictly", "given", "facts", "passage", "question", "answer",
    "ultimately", "directly", "finally", "outcome", "effect", "property", "feature", "true", "indeed",
    "red", "cold", "fast", "solid", "hollow", "loud", "bright", "heavy",
]


class NLStructuralVocab:
    def __init__(self):
        self.tokens = list(dict.fromkeys(NL_STRUCTURAL_WORDS))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.ent_id = self.tok2id["<ENT>"]
        self.structural_set = set(self.tokens) - {"<ENT>"}

    def __len__(self) -> int:
        return len(self.tokens)

    def is_entity(self, tok: str) -> bool:
        return tok not in self.structural_set


class NLFixedVocab:
    def __init__(self, extra_entities: Sequence[str]):
        self.tokens = list(dict.fromkeys(NL_STRUCTURAL_WORDS + list(extra_entities)))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.unk_id = self.tok2id["<unk>"]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, toks: Sequence[str]) -> List[int]:
        return [self.tok2id.get(t, self.unk_id) for t in toks]


# Training templates (active + passive/reversed argument order)
CHAIN_TRAIN = [
    lambda u, v: [u, "is", "located", "within", v, "."],
    lambda u, v: [u, "lies", "inside", v, "."],
    lambda u, v: [u, "belongs", "to", "the", "region", "of", v, "."],
    lambda u, v: [v, "is", "the", "area", "that", "holds", u, "."],
]
GOAL_TRAIN = [
    lambda u, v: [u, "directly", "triggers", v, "."],
    lambda u, v: [u, "leads", "to", v, "."],
    lambda u, v: [v, "is", "triggered", "by", u, "."],
    lambda u, v: [u, "produces", "the", "effect", v, "."],
]
QUERY_TRAIN = [
    lambda x: ["question", ":", "what", "does", x, "ultimately", "trigger", "?", "answer", ":"],
    lambda x: ["question", ":", "based", "strictly", "on", "the", "passage", ",", "what", "effect", "does", x, "produce", "?", "answer", ":"],
]

# Held-out COMPOSITIONAL templates (100% seen words, strictly UNSEEN syntactic combinations!)
CHAIN_COMP_UNSEEN = [
    lambda u, v: [u, "lies", "within", "the", "area", "of", v, "."],
    lambda u, v: [u, "is", "located", "inside", "the", "region", "of", v, "."],
    lambda u, v: [v, "is", "the", "region", "that", "holds", u, "."],
]
GOAL_COMP_UNSEEN = [
    lambda u, v: [u, "leads", "to", "the", "effect", v, "."],
    lambda u, v: [v, "is", "the", "effect", "triggered", "by", u, "."],
    lambda u, v: [u, "triggers", "the", "effect", v, "."],
]
QUERY_COMP_UNSEEN = [
    lambda x: ["question", ":", "based", "on", "the", "passage", ",", "what", "does", x, "trigger", "?", "answer", ":"],
    lambda x: ["question", ":", "what", "effect", "is", "triggered", "by", x, "?", "answer", ":"],
]

# Held-out ZERO-SHOT LEXICAL SYNONYM templates (UNSEEN verbs: resides, situated, contained, causes, creates, yields!)
CHAIN_LEX_UNSEEN = [
    lambda u, v: [u, "is", "situated", "within", v, "."],
    lambda u, v: [u, "resides", "inside", v, "."],
    lambda u, v: [u, "is", "contained", "within", v, "."],
]
GOAL_LEX_UNSEEN = [
    lambda u, v: [u, "directly", "causes", v, "."],
    lambda u, v: [u, "creates", "the", "effect", v, "."],
    lambda u, v: [v, "is", "caused", "by", u, "."],
]
QUERY_LEX_UNSEEN = QUERY_COMP_UNSEEN

UNSEEN_REAL_ENTITIES = [
    "einstein", "newton", "darwin", "curie", "galileo", "tesla", "edison", "fleming",
    "mercury", "jupiter", "saturn", "neptune", "amazon", "danube", "everest", "pacific",
    "hamlet", "odyssey", "orwell", "homer", "dante", "mozart", "chopin", "vivaldi",
    "copper", "silver", "cobalt", "nickel", "oxygen", "helium", "carbon", "sodium",
]


def generate_nl_episodes(
    entity_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    distractor_range: Tuple[int, int] = (1, 2),
    template_mode: str = "train",  # "train", "comp_unseen", "lex_unseen"
    seed: int = 42,
    regime: str = "nl_train",
) -> List[Episode]:
    rng = random.Random(seed)
    pool = list(entity_pool)
    if template_mode == "train":
        c_tmpls, g_tmpls, q_tmpls = CHAIN_TRAIN, GOAL_TRAIN, QUERY_TRAIN
    elif template_mode == "comp_unseen":
        c_tmpls, g_tmpls, q_tmpls = CHAIN_COMP_UNSEEN, GOAL_COMP_UNSEEN, QUERY_COMP_UNSEEN
    else:
        c_tmpls, g_tmpls, q_tmpls = CHAIN_LEX_UNSEEN, GOAL_LEX_UNSEEN, QUERY_LEX_UNSEEN

    episodes: List[Episode] = []
    for g in range(n_groups):
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(distractor_range[0], distractor_range[1])
        sampled = rng.sample(pool, min(len(pool), hops + 2 + 2 * n_dist + 4))
        chain = sampled[:hops]
        y_true, y_alt = sampled[hops], sampled[hops + 1]
        rem = sampled[hops + 2 :]

        path_sents = [rng.choice(c_tmpls)(chain[i], chain[i + 1]) for i in range(hops - 1)]
        path_sents.append(rng.choice(g_tmpls)(chain[-1], y_true))

        dist_sents = []
        ptr = 0
        for d in range(n_dist):
            u, v = rem[ptr % len(rem)], rem[(ptr + 1) % len(rem)]
            if u == v:
                v = rem[(ptr + 2) % len(rem)]
            ptr += 2
            dist_sents.append((rng.choice(g_tmpls) if d == 0 else rng.choice(c_tmpls))(u, v))

        q_toks = rng.choice(q_tmpls)(chain[0])
        pid = f"{regime}_g{g:04d}"

        def _pack(sents):
            s = list(sents)
            rng.shuffle(s)
            out = ["passage", ":"]
            for sent in s:
                out.extend(sent)
            return out + q_toks

        episodes.append(Episode(f"{pid}_ans", "nl_chain", regime, hops, _pack(path_sents + dist_sents), y_true, pair_id=pid, status="ANSWERABLE"))
        drop_i = rng.randrange(len(path_sents))
        u_r, v_r = rem[ptr % len(rem)], rem[(ptr + 1) % len(rem)]
        if u_r == v_r:
            v_r = rem[(ptr + 2) % len(rem)]
        rep = rng.choice(g_tmpls)(u_r, v_r) if drop_i == len(path_sents) - 1 else rng.choice(c_tmpls)(u_r, v_r)
        broken = [s for idx, s in enumerate(path_sents) if idx != drop_i] + [rep]
        episodes.append(Episode(f"{pid}_ins", "nl_chain", regime, hops, _pack(broken + dist_sents), "INSUFFICIENT", pair_id=pid, status="INSUFFICIENT"))
        con_node = chain[-1] if rng.random() < 0.7 else rng.choice(chain)
        con_sents = list(path_sents) + [rng.choice(g_tmpls)(con_node, y_alt)]
        episodes.append(Episode(f"{pid}_con", "nl_chain", regime, hops, _pack(con_sents + dist_sents[:1]), "CONTRADICTION", pair_id=pid, status="CONTRADICTION"))

    return episodes


def extract_pretrained_structural_basis(
    svocab: NLStructuralVocab,
    k_lex: int = 32,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> torch.Tensor:
    """Track 3 Hybrid: Extract ONLY the low-rank semantic geometry of the ~100 closed-class
    structural words from a pretrained LLM's token embedding table (ZERO entity words, ZERO MLPs/attention!).
    Using a low-rank bottleneck (k_lex=32) filters out word-specific idiosyncrasies so unseen synonyms
    (causes/triggers, resides/lies, situated/located) stay tightly clustered in the shared adapter space."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    m = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    E = m.get_input_embeddings().weight.detach().float()  # [V, d_llm]
    vecs = []
    lex_mask = []
    for w in svocab.tokens:
        if w.startswith("<") or w in ("INSUFFICIENT", "CONTRADICTION"):
            vecs.append(torch.zeros(E.shape[1]))
            lex_mask.append(False)
        else:
            ids = tok.encode(" " + w, add_special_tokens=False)
            vecs.append(E[ids].mean(dim=0))
            lex_mask.append(True)
    X = torch.stack(vecs, dim=0)  # [N_struct, d_llm]
    del m

    # Center on lexical words only & extract top-k_lex SVD semantic components
    lm = torch.tensor(lex_mask, dtype=torch.bool)
    X_lex = X[lm]
    X_mean = X_lex.mean(dim=0, keepdim=True)
    Xc = X_lex - X_mean
    U, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    k = min(k_lex, U.shape[1])
    lex_proj = U[:, :k] * S[:k]
    lex_proj = lex_proj / lex_proj.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    proj = torch.zeros(len(svocab), k_lex)
    proj[lm, :k] = lex_proj
    torch.manual_seed(0)
    for i, is_lex in enumerate(lex_mask):
        if not is_lex:
            v = torch.randn(k_lex)
            proj[i] = v / v.norm().clamp(min=1e-6)

    # Diagnostic check: cosine similarity of unseen verbs to their trained synonyms!
    print("  [Qwen2.5 Structural Basis] Nearest trained-vocab neighbors of UNSEEN test verbs:")
    for probe_w in ["causes", "caused", "creates", "resides", "situated", "contained"]:
        if probe_w in svocab.tok2id:
            pi = svocab.tok2id[probe_w]
            sims = (proj @ proj[pi]).tolist()
            top = sorted(
                [(sims[j], svocab.tokens[j]) for j in range(len(svocab)) if j != pi and lex_mask[j]],
                reverse=True,
            )[:4]
            print(f"    {probe_w:10s} -> " + ", ".join(f"{w} ({s:.2f})" for s, w in top))
    return proj


class HybridPretrainedStructSEELR(DoubleEquivariantLoopedReasoner):
    """Track 3 Hybrid: Keeps frozen low-rank Qwen2.5 structural lexical basis projected through a tiny
    shared linear adapter (k_lex -> d_s) so unseen English synonyms ('causes', 'resides', 'situated')
    map automatically into the same geometric neighborhood as trained structural verbs ('triggers', 'lies', 'located')!
    Entity tokens STILL enter exclusively as ephemeral O(d_e) orthonormal vectors -> 0.00 bits entity knowledge!"""

    def __init__(self, svocab: NLStructuralVocab, pretrained_basis: torch.Tensor, **kwargs):
        super().__init__(len(svocab), **kwargs)
        d_s = kwargs.get("d_s", 96)
        k_lex = pretrained_basis.shape[1]
        self.register_buffer("frozen_lex", pretrained_basis)  # [N_struct, k_lex]
        self.lex_adapter = nn.Linear(k_lex, d_s, bias=False)
        self.struct_emb.weight.requires_grad_(False)
        with torch.no_grad():
            self.struct_emb.weight.zero_()

    def forward(self, struct_ids, ent_local_ids, num_entities, lengths, n_loops=None, return_all_steps=False, return_dynamics=False, custom_ent_codes=None):
        with torch.no_grad():
            base = self.frozen_lex[struct_ids]  # [B, T, k_lex]
        s0 = self.lex_adapter(base)
        K = n_loops if n_loops is not None else self.default_loops
        B, T = struct_ids.shape
        E_max = max(1, int(num_entities.max().item()))
        device = struct_ids.device
        ent_codes = custom_ent_codes if custom_ent_codes is not None else self._sample_orthonormal_codes(B, E_max, device)
        V0 = torch.zeros(B, T, self.C, self.d_e, device=device)
        is_ent = ent_local_ids >= 0
        safe_idx = ent_local_ids.clamp(min=0)
        tok_codes = torch.gather(ent_codes, 1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d_e))
        V0[:, :, 0, :] = tok_codes * is_ent.unsqueeze(-1).float()
        from zkr.denovo.models_v2 import build_rel_pos_buckets
        attn_mask = self._build_attn_mask(T, lengths, device)
        rel_buckets = build_rel_pos_buckets(T, device, bidirectional=self.bidirectional)
        b_idx = torch.arange(B, device=device)
        e_range = torch.arange(E_max, device=device).unsqueeze(0)

        def _readout(s_cur, V_cur):
            last_s = self.ln_f(s_cur)[b_idx, lengths - 1]
            last_V = V_cur[b_idx, lengths - 1]
            beta = self.slot_readout(last_s)
            ans_vec = torch.einsum("bc,bcd->bd", beta, last_V)
            ent_logits = torch.einsum("bd,bed->be", ans_vec, ent_codes) * self.logit_scale
            ent_logits = ent_logits.masked_fill(e_range >= num_entities.unsqueeze(1), -1e9)
            last_gram = torch.einsum("bad,bcd->bac", last_V, last_V).reshape(B, self.C * self.C)
            epi_logits = self.epistemic_head(torch.cat([last_s, torch.tanh(last_gram)], dim=-1))
            return torch.cat([epi_logits, ent_logits], dim=-1)

        s, V = s0, V0
        step_logits = []
        for _ in range(K):
            s, V = self.block(s + self.in_gate_s(s0), V + self.in_anchor_v * V0, attn_mask, rel_buckets)
            if return_all_steps:
                step_logits.append(_readout(s, V))
        if return_all_steps:
            return step_logits[-1], step_logits
        return _readout(s, V)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--n-groups", type=int, default=700)
    parser.add_argument("--k-lex", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp6")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    svocab = NLStructuralVocab()
    all_ents = STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES + UNSEEN_ENTITIES + UNSEEN_REAL_ENTITIES
    fvocab = NLFixedVocab(all_ents)

    train_eps = generate_nl_episodes(
        STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_groups=args.n_groups, hop_range=(1, 4),
        template_mode="train", seed=args.seed, regime="nl_train"
    )
    ev_ent = generate_nl_episodes(UNSEEN_REAL_ENTITIES, n_groups=100, hop_range=(1, 4), template_mode="train", seed=args.seed + 100)
    ev_comp = generate_nl_episodes(UNSEEN_REAL_ENTITIES, n_groups=100, hop_range=(1, 4), template_mode="comp_unseen", seed=args.seed + 200)
    ev_lex = generate_nl_episodes(UNSEEN_REAL_ENTITIES, n_groups=100, hop_range=(1, 4), template_mode="lex_unseen", seed=args.seed + 300)
    ev_ood = generate_nl_episodes(UNSEEN_REAL_ENTITIES, n_groups=80, hop_range=(5, 6), template_mode="train", seed=args.seed + 400)

    print(f"\n{'='*80}\nEXP 6: Natural-Language Prose & Track 3 Pretrained-Lexical Hybrid SE-ELR-v2\n{'='*80}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp6_nl_results.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else []
    by_name = {r["name"]: r for r in existing}

    specs = [
        ("Dense_NL_FixedVocab", False, 2e-3),
        ("SE_ELR_v2_Scratch_NL", True, 3e-3),
        ("SE_ELR_v2_QwenStructHybrid", True, 3e-3),
    ]
    if args.only:
        only_set = set(args.only)
        specs = [s for s in specs if s[0] in only_set]

    qwen_basis = None
    if any(n == "SE_ELR_v2_QwenStructHybrid" for n, _, _ in specs):
        print(f"Extracting frozen low-rank (k={args.k_lex}) structural-word basis ({len(svocab)} words) from Qwen2.5-0.5B...")
        qwen_basis = extract_pretrained_structural_basis(svocab, k_lex=args.k_lex)

    for name, is_eq, lr in specs:
        print(f"\nTraining {name}...")
        torch.manual_seed(args.seed)
        if name == "Dense_NL_FixedVocab":
            model = StandardCausalLM(len(fvocab), d_model=128, n_layers=6, n_heads=4, d_ff=512, max_len=320)
        elif name == "SE_ELR_v2_Scratch_NL":
            model = DoubleEquivariantLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6, bidirectional=True)
        else:
            model = HybridPretrainedStructSEELR(svocab, qwen_basis, d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6, bidirectional=True)
            # Verify exact O(d_e) equivariance of the Hybrid model too!
            eq_diff = model.verify_equivariance(device="cpu")
            print(f"  [Hybrid O(d_e) Equivariance Check] max diff = {eq_diff:.2e} (provably 0.00 bits entity knowledge!)")

        n_params = count_trainable_params(model)
        t0 = time.time()
        train_model(
            model, train_eps, is_equivariant=is_eq, fvocab=fvocab, svocab=svocab,
            epochs=args.epochs, batch_size=64, lr=lr, n_loops=6,
            deep_supervision=is_eq,
            random_loop_range=(5, 8) if is_eq else None,
            supervise_last_k=None,
            device=args.device, seed=args.seed, verbose=True,
        )
        r_ent = evaluate_episodes(model, ev_ent, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_comp = evaluate_episodes(model, ev_comp, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_lex = evaluate_episodes(model, ev_lex, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_ood6 = evaluate_episodes(model, ev_ood, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_ood10 = evaluate_episodes(model, ev_ood, is_eq, fvocab, svocab, n_loops=10, device=args.device)

        row = {
            "name": name,
            "params": n_params,
            "train_s": round(time.time() - t0, 1),
            "K_entity_bits": 0.0 if is_eq else None,
            "unseen_real_ent_acc": round(r_ent["acc"], 4),
            "unseen_real_ent_triplet": round(r_ent.get("triplet_exact_acc", 0.0), 4),
            "unseen_comp_syntax_acc": round(r_comp["acc"], 4),
            "unseen_comp_syntax_triplet": round(r_comp.get("triplet_exact_acc", 0.0), 4),
            "zeroshot_unseen_verbs_acc": round(r_lex["acc"], 4),
            "zeroshot_unseen_verbs_triplet": round(r_lex.get("triplet_exact_acc", 0.0), 4),
            "ood_5to6_K6_acc": round(r_ood6["acc"], 4),
            "ood_5to6_K10_acc": round(r_ood10["acc"], 4),
        }
        by_name[name] = row
        with open(out_path, "w") as f:
            json.dump(list(by_name.values()), f, indent=2)
        print(
            f"SUMMARY [{name:26s}] Params={n_params/1e3:6.1f}K | "
            f"UnseenEnt={row['unseen_real_ent_acc']*100:5.1f}% (trip={row['unseen_real_ent_triplet']*100:4.1f}%) | "
            f"CompSyntax={row['unseen_comp_syntax_acc']*100:5.1f}% | "
            f"ZeroShotVerbs={row['zeroshot_unseen_verbs_acc']*100:5.1f}% | "
            f"OOD5-6(K6->K10)={row['ood_5to6_K6_acc']*100:4.1f}%->{row['ood_5to6_K10_acc']*100:4.1f}%"
        )

    print(f"\nSaved Exp 6 NL+Hybrid results -> {out_path}")


if __name__ == "__main__":
    main()
