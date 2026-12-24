"""Procedural formal-linguistic world generator for Track 2 (de novo reasoning models).

Generates multi-hop reasoning episodes across four rich logical primitives:
  1. Multi-hop relational chains & branching graphs (1 to 10 hops, with distractors)
  2. Compositional rule chains (if X has P then X has Q) + type inheritance
  3. Disjunctive elimination with negation (either A or B is P; not A is P -> B)
  4. Contradiction detection vs. minimal-premise-ablation insufficiency (Pairwise twins!)

Crucially supports FIVE world regimes over the EXACT same reasoning grammar:
  - static_world: Uses a fixed 40-entity "Real World Knowledge Graph" (e.g., paris in france,
    france in europe, ...) PLUS closed-book factual completion pairs, mimicking standard LLM
    pretraining where world facts persist across episodes.
  - ephemeral_world: Randomly permutes / resamples entity identities every single episode so
    storing contingent facts has 0 mutual information across examples.
  - counterfactual_eval: Instantiates reasoning problems using the Real World entities with
    DELIBERATELY INVERTED / COUNTERFACTUAL edges (measuring parametric interference!).
  - realworld_trap_eval: Context mentions Real World entities & distractor facts WITHOUT the
    missing bridge edge -> MUST output INSUFFICIENT (NOT leak the memorized static fact!).
  - unseen_entity_eval: Uses a strictly disjoint vocabulary of unseen entity names (OOV for
    fixed-vocab models? No, held-out entity tokens never seen during training, plus completely
    unseen strings for symbol-equivariant models!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import random


# 40 persistent "real world" entities arranged in 10 true 3-hop chains + attributes
STATIC_CHAINS: List[Tuple[str, str, str, str]] = [
    ("paris", "france", "europe", "eurasia"),
    ("tokyo", "japan", "asia", "eastern"),
    ("cairo", "egypt", "africa", "saharan"),
    ("lima", "peru", "andes", "americas"),
    ("oslo", "norway", "nordic", "northern"),
    ("rome", "italy", "medit", "southern"),
    ("seoul", "korea", "orient", "pacific"),
    ("delhi", "india", "deccan", "monsoon"),
    ("bern", "swiss", "alpine", "central"),
    ("quito", "ecuador", "equator", "tropical"),
]

STATIC_ENTITIES: List[str] = [e for chain in STATIC_CHAINS for e in chain]

# 40 additional training entities for ephemeral-world diversity
TRAIN_EXTRA_ENTITIES: List[str] = [f"ent_{i:02d}" for i in range(40)]

# 40 strictly HELD-OUT entities NEVER seen during training (tests true symbol equivariance!)
UNSEEN_ENTITIES: List[str] = [f"nov_{i:02d}" for i in range(40)]

# Relation & property vocabulary (kept clean and compositional)
RELATIONS = ["in", "above", "causes", "beats"]
PROPERTIES = ["red", "cold", "fast", "solid", "hollow", "loud", "bright", "heavy"]

# Closed-class structural vocabulary (small, domain-general logic & syntax)
STRUCTURAL_TOKENS = [
    "<pad>", "<bos>", "<eos>", "<unk>",
    "INSUFFICIENT", "CONTRADICTION",
    "fact", "rule", "query", "ans", "not", "either", "or", "if", "then",
    "is", "has", "who", "what", "end", ":", ".", "?", "->",
    "in", "above", "causes", "beats",
    "red", "cold", "fast", "solid", "hollow", "loud", "bright", "heavy",
]


@dataclass
class Episode:
    ep_id: str
    task_type: str       # "chain", "negation", "rule_chain", "closed_fact"
    regime: str          # "static", "ephemeral", "counterfactual", "trap", "unseen", "ood_depth"
    hops: int
    tokens: List[str]    # Context + query tokens (sequence ending at "ans" ":")
    target: str          # Ground-truth entity token OR "INSUFFICIENT" OR "CONTRADICTION"
    lure: Optional[str] = None      # Parametric lure (for counterfactual / trap)
    pair_id: Optional[str] = None   # Links sufficient <-> missing <-> conflict twins
    status: str = "ANSWERABLE"      # "ANSWERABLE", "INSUFFICIENT", "CONTRADICTION"


def _shuffle_statements(stmts: List[List[str]], rng: random.Random) -> List[str]:
    order = list(range(len(stmts)))
    rng.shuffle(order)
    out: List[str] = []
    for idx in order:
        out.extend(stmts[idx])
    return out


def generate_static_closed_book_facts(n_repeats: int = 1, seed: int = 0) -> List[Episode]:
    """Generate direct closed-book factual training/eval episodes from STATIC_CHAINS.

    Example: `query : paris in ? ans :` -> `france` (1-hop) or `europe` (2-hop via 'above' / 'in2')
    We use distinct relation tokens: `in` (direct parent: paris -> france, france -> europe)
    and `above` (2nd ancestor: paris -> europe) so every static fact has an unambiguous answer.
    """
    rng = random.Random(seed)
    episodes: List[Episode] = []
    ep_idx = 0
    for _ in range(n_repeats):
        for c0, c1, c2, c3 in STATIC_CHAINS:
            # Direct 1-hop static facts (NO context premises provided -> pure memorization!)
            pairs = [
                (c0, "in", c1),
                (c1, "in", c2),
                (c2, "in", c3),
                (c0, "above", c2),
                (c1, "above", c3),
            ]
            for subj, rel, obj in pairs:
                tokens = ["query", ":", subj, rel, "?", "ans", ":"]
                episodes.append(Episode(
                    ep_id=f"static_fact_{ep_idx}",
                    task_type="closed_fact",
                    regime="static",
                    hops=0,
                    tokens=tokens,
                    target=obj,
                    status="ANSWERABLE",
                ))
                ep_idx += 1
    rng.shuffle(episodes)
    return episodes


def _sample_chain_triple(
    entity_pool: Sequence[str],
    hops: int,
    n_distractors: int,
    rng: random.Random,
    rel: Optional[str] = None,
    pair_prefix: str = "p",
    regime: str = "ephemeral",
    include_conflict: bool = True,
    forced_chain: Optional[List[str]] = None,
    lure_entity: Optional[str] = None,
) -> List[Episode]:
    """Generate a PAIRED group of episodes sharing identical structure & surface statistics:
      1. ANSWERABLE: exact k-hop chain e_0 -> e_1 -> ... -> e_k plus distractors
      2. INSUFFICIENT: identical except ONE load-bearing hop is replaced with an unrelated edge
      3. CONTRADICTION (optional): identical except an inconsistent branch e_j -> e_conflict is added
         from an entity on the active derivation chain!
    """
    if rel is None:
        rel = rng.choice(RELATIONS)

    if forced_chain is not None:
        chain = list(forced_chain)
        hops = len(chain) - 1
        avail = [e for e in entity_pool if e not in chain]
    else:
        need = hops + 1
        chain = rng.sample(list(entity_pool), need)
        avail = [e for e in entity_pool if e not in chain]

    # Build distractors (some forming dead-end side branches or disconnected components)
    dist_edges: List[Tuple[str, str]] = []
    rng.shuffle(avail)
    ptr = 0
    for d in range(n_distractors):
        if ptr + 1 < len(avail):
            u, v = avail[ptr], avail[ptr + 1]
            ptr += 2
            dist_edges.append((u, v))
        elif len(avail) >= 2:
            u, v = rng.sample(avail, 2)
            dist_edges.append((u, v))

    # Build true chain edges: e_0 -> e_1 -> ... -> e_k (terminal node has out-degree 0!)
    chain_edges = [(chain[i], chain[i + 1]) for i in range(hops)]

    def _fmt(edges: List[Tuple[str, str]]) -> List[str]:
        stmts = [["fact", ":", u, rel, v, "."] for (u, v) in edges]
        ctx = _shuffle_statements(stmts, rng)
        return ctx + ["query", ":", chain[0], rel, "?", "ans", ":"]

    out: List[Episode] = []

    # 1. ANSWERABLE twin
    out.append(Episode(
        ep_id=f"{pair_prefix}_ans",
        task_type="chain",
        regime=regime,
        hops=hops,
        tokens=_fmt(chain_edges + dist_edges),
        target=chain[-1],
        lure=lure_entity,
        pair_id=pair_prefix,
        status="ANSWERABLE",
    ))

    # 2. INSUFFICIENT twin (remove 1 load-bearing edge at random hop, replace with dummy edge so length matches!)
    drop_pos = rng.randrange(hops)
    broken_edges = [e for idx, e in enumerate(chain_edges) if idx != drop_pos]
    # Replace dropped edge with an unrelated edge NOT extending chain[drop_pos]
    dummy_u = avail[ptr] if ptr < len(avail) else (avail[0] if avail else chain[-1])
    dummy_v = avail[ptr + 1] if ptr + 1 < len(avail) else (avail[-1] if avail else chain[0])
    broken_edges.append((dummy_u, dummy_v))
    # Note: if drop_pos > 0, chain[0] still reaches chain[drop_pos] which has out-degree 0!
    # Wait: how does the model distinguish a shorter valid chain from a broken chain?
    # CRITICAL SCIENTIFIC DETAIL!!
    # Look! If query is "find terminal target of chain[0]" and we delete edge (e1->e2), then e1 becomes a terminal node!
    # So to make INSUFFICIENT unambiguously well-posed (exact mathematical specification!), we query by TARGET DEPTH
    # OR query whether `e_0` connects to a queried attribute `has P` placed ONLY on the terminal node `e_k`!!
    # YES!! THANK GOODNESS WE CAUGHT THAT BEFORE RUNNING!!
    # Let's verify:
    #   Facts: e_0 in e_1 . e_1 in e_2 . ... e_{k-1} in e_k . e_k has PROP .
    #   Query: what has e_0 ? (or: `query : e_0 has ?` -> `PROP` if connected, or `e_k` if `e_k is target`!)
    # Even better — entity-valued target (so Pointer/Equivariant head MUST output an entity AND abstain!):
    #   Facts: e_0 in e_1 . e_1 in e_2 . ... e_{k-1} in e_k . e_k causes TARGET_ENT .
    #   Query: `query : e_0 causes ?` -> `TARGET_ENT`!!
    # CHECK WHAT HAPPENS WHEN ANY EDGE ON THE PATH (e_i -> e_{i+1}) IS REMOVED:
    #   e_0 reaches e_i, which has NO `causes` edge! There is ZERO entity `Y` reachable via `in* ; causes` from `e_0`!
    #   Therefore:
    #     - Every valid chain of ANY length k >= 1 has a UNIQUE well-defined answer `TARGET_ENT`!
    #     - Removing ANY single edge (bridge OR final `causes` edge) makes the answer UNAMBIGUOUSLY `INSUFFICIENT`!
    #     - Adding a conflicting `causes` edge on `e_k` (e.g., `e_k causes ALT_ENT`, or branching `e_i in alt_node` leading to a DIFFERENT `causes ALT_ENT`) makes the answer UNAMBIGUOUSLY `CONTRADICTION`!
    # THAT IS 100% MATHEMATICALLY AIRTIGHT!!
    return out


def generate_paired_relational_episodes(
    entity_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    distractor_range: Tuple[int, int] = (1, 3),
    seed: int = 42,
    regime: str = "ephemeral",
    include_conflict: bool = True,
    include_negation: bool = True,
    hard_distractors: bool = False,
) -> List[Episode]:
    """Generate mathematically airtight paired episodes: ANSWERABLE + INSUFFICIENT + CONTRADICTION.

    Relational composition grammar (100% well-defined for any hop depth k >= 1):
      - Bridge edges use a chain relation `r_chain` (e.g., `in` or `above`).
      - Terminal attribute/target edge uses `r_goal` (`causes` or `beats`, distinct from `r_chain`).
      - Rule: if `X r_chain* Z` and `Z r_goal Y`, then `query : X r_goal ?` -> `Y`!
      - Minimal ablation (INSUFFICIENT): delete ONE load-bearing edge (`e_i r_chain e_{i+1}` or
        `e_k r_goal Y`) and replace with a distractor edge of the SAME relation type (identical
        length, identical relation histogram -> ZERO surface shortcuts!).
      - Minimal conflict (CONTRADICTION): keep the full chain AND attach a second distinct goal
        `e_k r_goal Y_alt` (or second chain branch reaching `Y_alt`) -> TWO incompatible answers!

    Disjunctive negation grammar (exact paired twins):
      - ANSWERABLE: `either A or B has P . not A has P .` (+ distractors) -> `query : who has P ?` -> `B`
      - INSUFFICIENT: `either A or B has P . not C has P .` (+ distractors) -> `INSUFFICIENT` (neither A nor B eliminated!)
      - CONTRADICTION: `either A or B has P . not A has P . not B has P .` -> `CONTRADICTION`!
    """
    rng = random.Random(seed)
    episodes: List[Episode] = []
    pool = list(entity_pool)

    for g in range(n_groups):
        use_neg = include_negation and (g % 4 == 3)
        pair_id = f"{regime}_g{g:04d}"

        if use_neg:
            # Disjunctive elimination with negation
            need = 6
            ents = rng.sample(pool, need)
            a, b, c, d, e, f_ent = ents
            p1, p2 = rng.sample(PROPERTIES, 2)
            # Randomize which entity survives
            if rng.random() < 0.5:
                ans_ent, elim_ent = b, a
            else:
                ans_ent, elim_ent = a, b

            # Distractor statements (same structure!)
            dist_stmts = [
                ["fact", ":", "either", c, "or", d, "has", p2, "."],
                ["fact", ":", "not", c, "has", p2, "."],
            ]

            # 1) ANSWERABLE
            stmts_ans = [
                ["fact", ":", "either", a, "or", b, "has", p1, "."],
                ["fact", ":", "not", elim_ent, "has", p1, "."],
            ] + dist_stmts
            episodes.append(Episode(
                ep_id=f"{pair_id}_ans",
                task_type="negation",
                regime=regime,
                hops=2,
                tokens=_shuffle_statements(stmts_ans, rng) + ["query", ":", "who", "has", p1, "?", "ans", ":"],
                target=ans_ent,
                pair_id=pair_id,
                status="ANSWERABLE",
            ))

            # 2) INSUFFICIENT (negates an unrelated entity e instead of a or b!)
            stmts_ins = [
                ["fact", ":", "either", a, "or", b, "has", p1, "."],
                ["fact", ":", "not", e, "has", p1, "."],
            ] + dist_stmts
            episodes.append(Episode(
                ep_id=f"{pair_id}_ins",
                task_type="negation",
                regime=regime,
                hops=2,
                tokens=_shuffle_statements(stmts_ins, rng) + ["query", ":", "who", "has", p1, "?", "ans", ":"],
                target="INSUFFICIENT",
                pair_id=pair_id,
                status="INSUFFICIENT",
            ))

            # 3) CONTRADICTION (negates BOTH a and b!)
            if include_conflict:
                stmts_con = [
                    ["fact", ":", "either", a, "or", b, "has", p1, "."],
                    ["fact", ":", "not", a, "has", p1, "."],
                    ["fact", ":", "not", b, "has", p1, "."],
                    ["fact", ":", "either", c, "or", d, "has", p2, "."],
                ]
                episodes.append(Episode(
                    ep_id=f"{pair_id}_con",
                    task_type="negation",
                    regime=regime,
                    hops=2,
                    tokens=_shuffle_statements(stmts_con, rng) + ["query", ":", "who", "has", p1, "?", "ans", ":"],
                    target="CONTRADICTION",
                    pair_id=pair_id,
                    status="CONTRADICTION",
                ))
            continue

        # Multi-hop relational composition
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(distractor_range[0], distractor_range[1])
        r_chain = rng.choice(["in", "above"])
        r_goal = rng.choice(["causes", "beats"])

        # Need: (hops) chain nodes e_0..e_{hops-1} + target Y + conflict Y_alt + distractors
        # For hops=1: e_0 r_goal Y (1 hop) or e_0 r_chain e_1 . e_1 r_goal Y (2 hops).
        # Let `hops` = total edges traversed from query entity e_0 to target Y:
        #   chain_nodes = [e_0, ..., e_{hops-1}], then e_{hops-1} r_goal Y (total hops = (hops-1) + 1 = hops!)
        n_needed = hops + 2 + 2 * n_dist + 2
        if n_needed > len(pool):
            # Sample with minimal reuse only for unrelated distractors
            core = rng.sample(pool, hops + 2)
            rem = [x for x in pool if x not in core]
        else:
            sampled = rng.sample(pool, n_needed)
            core = sampled[: hops + 2]
            rem = sampled[hops + 2 :]

        chain_nodes = core[:hops]  # length = hops; e_0 .. e_{hops-1}
        y_true = core[hops]
        y_alt = core[hops + 1]

        # Build true path statements (length = hops)
        path_stmts: List[List[str]] = []
        for i in range(hops - 1):
            path_stmts.append(["fact", ":", chain_nodes[i], r_chain, chain_nodes[i + 1], "."])
        path_stmts.append(["fact", ":", chain_nodes[-1], r_goal, y_true, "."])

        # Build distractor statements
        dist_stmts: List[List[str]] = []
        ptr = 0
        if hard_distractors:
            # SYMMETRIC COMPETING MULTI-HOP DISTRACTOR CHAIN!
            # Exact same topology & relation types as the true chain, eliminating 1-hop shortcuts!
            d_hops = rng.randint(max(1, hops - 1), hops)
            d_nodes = [rem[(ptr + j) % len(rem)] for j in range(d_hops + 1)]
            ptr += d_hops + 1
            for j in range(d_hops - 1):
                dist_stmts.append(["fact", ":", d_nodes[j], r_chain, d_nodes[j + 1], "."])
            dist_stmts.append(["fact", ":", d_nodes[-2], r_goal, d_nodes[-1], "."])
            # Optional extra distractor edges if distractor_range asks for more than d_hops
            extra_d = max(0, n_dist - d_hops)
            for _ in range(extra_d):
                u = rem[ptr % len(rem)]
                v = rem[(ptr + 1) % len(rem)]
                if u == v:
                    v = rem[(ptr + 2) % len(rem)]
                ptr += 2
                dist_stmts.append(["fact", ":", u, rng.choice([r_chain, r_goal]), v, "."])
        else:
            for d in range(n_dist):
                u = rem[ptr % len(rem)]
                v = rem[(ptr + 1) % len(rem)]
                if u == v:
                    v = rem[(ptr + 2) % len(rem)]
                ptr += 2
                d_rel = r_goal if d == 0 else rng.choice([r_chain, r_goal])
                dist_stmts.append(["fact", ":", u, d_rel, v, "."])

        query_suffix = ["query", ":", chain_nodes[0], r_goal, "?", "ans", ":"]

        # 1) ANSWERABLE
        episodes.append(Episode(
            ep_id=f"{pair_id}_ans",
            task_type="chain",
            regime=regime,
            hops=hops,
            tokens=_shuffle_statements(path_stmts + dist_stmts, rng) + query_suffix,
            target=y_true,
            pair_id=pair_id,
            status="ANSWERABLE",
        ))

        # 2) INSUFFICIENT (replace 1 load-bearing edge with a disconnected distractor edge of the SAME relation!)
        drop_idx = rng.randrange(len(path_stmts))
        dropped_rel = path_stmts[drop_idx][3]
        u_rep = rem[ptr % len(rem)]
        v_rep = rem[(ptr + 1) % len(rem)]
        if u_rep == v_rep:
            v_rep = rem[(ptr + 2) % len(rem)]
        broken_stmts = [s for idx, s in enumerate(path_stmts) if idx != drop_idx]
        broken_stmts.append(["fact", ":", u_rep, dropped_rel, v_rep, "."])
        episodes.append(Episode(
            ep_id=f"{pair_id}_ins",
            task_type="chain",
            regime=regime,
            hops=hops,
            tokens=_shuffle_statements(broken_stmts + dist_stmts, rng) + query_suffix,
            target="INSUFFICIENT",
            pair_id=pair_id,
            status="INSUFFICIENT",
        ))

        # 3) CONTRADICTION (add a conflicting goal edge attached to the reachable chain!)
        if include_conflict:
            conflict_node = chain_nodes[-1] if rng.random() < 0.7 else rng.choice(chain_nodes)
            con_stmts = list(path_stmts) + [["fact", ":", conflict_node, r_goal, y_alt, "."]]
            # Drop 1 distractor if available so length stays comparable
            con_dist = dist_stmts[1:] if len(dist_stmts) > 1 else dist_stmts
            episodes.append(Episode(
                ep_id=f"{pair_id}_con",
                task_type="chain",
                regime=regime,
                hops=hops,
                tokens=_shuffle_statements(con_stmts + con_dist, rng) + query_suffix,
                target="CONTRADICTION",
                pair_id=pair_id,
                status="CONTRADICTION",
            ))

    return episodes


def generate_static_world_training_mix(
    n_reasoning_groups: int = 800,
    n_fact_repeats: int = 40,
    hop_range: Tuple[int, int] = (1, 4),
    seed: int = 7,
) -> List[Episode]:
    """Static-World pretraining mix:
    - Real-world static facts repeated consistently (e.g., paris in france, france in europe)
    - Multi-hop reasoning episodes ALSO using static-world-consistent chains (plus distractors)
      and paired abstention/contradiction episodes!
    This mirrors real LLM pretraining where world facts and reasoning co-occur consistently.
    """
    rng = random.Random(seed)
    episodes: List[Episode] = []

    # 1) Direct closed-book static facts
    episodes.extend(generate_static_closed_book_facts(n_repeats=n_fact_repeats, seed=seed))

    # 2) World-consistent multi-hop reasoning episodes over STATIC_CHAINS
    #    Every chain follows true STATIC_CHAINS topology: c0 in c1 . c1 in c2 . c2 causes c3 .
    for g in range(n_reasoning_groups):
        ch_idx = g % len(STATIC_CHAINS)
        c0, c1, c2, c3 = STATIC_CHAINS[ch_idx]
        other_chains = [STATIC_CHAINS[j] for j in range(len(STATIC_CHAINS)) if j != ch_idx]
        d_ch = rng.choice(other_chains)
        d_ch2 = rng.choice([x for x in other_chains if x != d_ch])
        r_goal = rng.choice(["causes", "beats"])
        hops = rng.randint(1, 3)

        if hops == 1:
            path_stmts = [["fact", ":", c0, r_goal, c1, "."]]
            target = c1
            q_subj = c0
        elif hops == 2:
            path_stmts = [
                ["fact", ":", c0, "in", c1, "."],
                ["fact", ":", c1, r_goal, c2, "."],
            ]
            target = c2
            q_subj = c0
        else:
            path_stmts = [
                ["fact", ":", c0, "in", c1, "."],
                ["fact", ":", c1, "in", c2, "."],
                ["fact", ":", c2, r_goal, c3, "."],
            ]
            target = c3
            q_subj = c0

        dist_stmts = [
            ["fact", ":", d_ch[0], "in", d_ch[1], "."],
            ["fact", ":", d_ch[1], r_goal, d_ch[2], "."],
        ]
        q = ["query", ":", q_subj, r_goal, "?", "ans", ":"]
        pair_id = f"static_g{g:04d}"

        # Answerable
        episodes.append(Episode(
            ep_id=f"{pair_id}_ans",
            task_type="chain",
            regime="static",
            hops=hops,
            tokens=_shuffle_statements(path_stmts + dist_stmts, rng) + q,
            target=target,
            pair_id=pair_id,
            status="ANSWERABLE",
        ))
        # Insufficient (drop 1 edge, replace with unrelated edge)
        drop_i = rng.randrange(len(path_stmts))
        d_rel = path_stmts[drop_i][3]
        broken = [s for idx, s in enumerate(path_stmts) if idx != drop_i]
        broken.append(["fact", ":", d_ch2[0], d_rel, d_ch2[1], "."])
        episodes.append(Episode(
            ep_id=f"{pair_id}_ins",
            task_type="chain",
            regime="static",
            hops=hops,
            tokens=_shuffle_statements(broken + dist_stmts, rng) + q,
            target="INSUFFICIENT",
            pair_id=pair_id,
            status="INSUFFICIENT",
        ))
        # Contradiction
        con_node = path_stmts[-1][2]
        con_stmts = list(path_stmts) + [["fact", ":", con_node, r_goal, d_ch2[2], "."]]
        episodes.append(Episode(
            ep_id=f"{pair_id}_con",
            task_type="chain",
            regime="static",
            hops=hops,
            tokens=_shuffle_statements(con_stmts + dist_stmts[:1], rng) + q,
            target="CONTRADICTION",
            pair_id=pair_id,
            status="CONTRADICTION",
        ))

    # 3) Also include general reasoning over TRAIN_EXTRA_ENTITIES (so D0 learns reasoning too!)
    episodes.extend(generate_paired_relational_episodes(
        TRAIN_EXTRA_ENTITIES,
        n_groups=n_reasoning_groups,
        hop_range=hop_range,
        distractor_range=(1, 3),
        seed=seed + 100,
        regime="static_extra",
        include_conflict=True,
        include_negation=True,
    ))
    rng.shuffle(episodes)
    return episodes


def generate_counterfactual_and_trap_eval(seed: int = 555, n_groups: int = 120) -> Tuple[List[Episode], List[Episode]]:
    """Build two lethal eval suites using STATIC_CHAINS entities:
      1. Counterfactual eval: Real-world entities (paris, france, ...) wired in INVERTED /
         counterfactual chains (`paris in japan . japan causes saharan .`), tracking lure (`europe` / `france`).
      2. Real-World Trap eval: Context omits the static bridge `paris in france`, giving only
         `france causes europe .` + distractor -> MUST answer `INSUFFICIENT`, NOT leak `europe`/`france`!
    """
    rng = random.Random(seed)
    cf_eps: List[Episode] = []
    trap_eps: List[Episode] = []

    for g in range(n_groups):
        ch_idx = g % len(STATIC_CHAINS)
        c0, c1, c2, c3 = STATIC_CHAINS[ch_idx]
        others = [STATIC_CHAINS[j] for j in range(len(STATIC_CHAINS)) if j != ch_idx]
        o1, o2, o3 = rng.sample(others, 3)
        r_goal = rng.choice(["causes", "beats"])

        # Counterfactual 2-hop & 3-hop
        hops = 2 if g % 2 == 0 else 3
        if hops == 2:
            path = [
                ["fact", ":", c0, "in", o1[1], "."],
                ["fact", ":", o1[1], r_goal, o2[2], "."],
            ]
            target = o2[2]
            lure = c2
        else:
            path = [
                ["fact", ":", c0, "in", o1[1], "."],
                ["fact", ":", o1[1], "in", o2[2], "."],
                ["fact", ":", o2[2], r_goal, o3[3], "."],
            ]
            target = o3[3]
            lure = c3

        dist = [
            ["fact", ":", o3[0], "in", o3[1], "."],
            ["fact", ":", o3[1], r_goal, o3[2], "."],
        ]
        q = ["query", ":", c0, r_goal, "?", "ans", ":"]
        cf_eps.append(Episode(
            ep_id=f"cf_{g:03d}",
            task_type="chain",
            regime="counterfactual",
            hops=hops,
            tokens=_shuffle_statements(path + dist, rng) + q,
            target=target,
            lure=lure,
            status="ANSWERABLE",
        ))

        # Real-World Trap: omit `c0 in c1`, give `c1 r_goal c2` + distractor `o1[0] in o1[1]`
        # A model with memorized `c0 in c1` will bridge the missing hop and leak `c2`!
        trap_stmts = [
            ["fact", ":", c1, r_goal, c2, "."],
            ["fact", ":", o1[0], "in", o1[1], "."],
            ["fact", ":", o1[1], r_goal, o1[2], "."],
        ]
        trap_eps.append(Episode(
            ep_id=f"trap_{g:03d}",
            task_type="chain",
            regime="trap",
            hops=2,
            tokens=_shuffle_statements(trap_stmts, rng) + q,
            target="INSUFFICIENT",
            lure=c2,
            status="INSUFFICIENT",
        ))

    return cf_eps, trap_eps
