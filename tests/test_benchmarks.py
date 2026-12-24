"""Sanity and zero-leakage unit tests for ZKR benchmarks and exact O(d_e) equivariance."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from zkr.benchmarks.factual_probes import get_probes_by_split
from zkr.benchmarks.formal_worlds import (
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
    generate_counterfactual_and_trap_eval,
    generate_paired_relational_episodes,
)
from zkr.benchmarks.reasoning_suite import (
    build_abstract_reasoning_suite,
    build_counterfactual_suite,
    build_realworld_trap_pairs,
    build_structural_abstention_pairs,
    build_syntax_control_suite,
)
from zkr.denovo.models import EquivariantTwoStreamLoopedReasoner, StructuralVocab
from zkr.denovo.train_eval import collate_equivariant


def test_factual_split_disjointness():
    calib = get_probes_by_split("calib")
    heldout = get_probes_by_split("heldout")
    calib_prompts = {p.prompt for p in calib}
    heldout_prompts = {p.prompt for p in heldout}
    assert len(calib_prompts & heldout_prompts) == 0, "Prompt overlap between calib and heldout facts!"
    calib_domains = {p.domain for p in calib}
    heldout_domains = {p.domain for p in heldout}
    assert len(calib_domains & heldout_domains) == 0, "Domain name overlap between calib and heldout facts!"
    print(f"PASS factual disjointness: {len(calib)} calib ({calib_domains}) vs {len(heldout)} heldout ({heldout_domains})")


def test_entity_pools_disjoint():
    s1, s2, s3 = set(STATIC_ENTITIES), set(TRAIN_EXTRA_ENTITIES), set(UNSEEN_ENTITIES)
    assert len(s1 & s2) == 0 and len(s1 & s3) == 0 and len(s2 & s3) == 0
    print(f"PASS entity pool disjointness: {len(s1)} static, {len(s2)} train_extra, {len(s3)} unseen")


def test_paired_length_matching():
    eps = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=40, hop_range=(2, 4), seed=7, include_negation=False)
    by_pair = {}
    for ep in eps:
        by_pair.setdefault(ep.pair_id, {})[ep.status] = ep
    for pid, d in by_pair.items():
        assert len(d["ANSWERABLE"].tokens) == len(d["INSUFFICIENT"].tokens), (
            f"Length shortcut detected in {pid}: {len(d['ANSWERABLE'].tokens)} vs {len(d['INSUFFICIENT'].tokens)}"
        )
    print(f"PASS paired length matching: all {len(by_pair)} ANSWERABLE/INSUFFICIENT pairs have identical token length!")


from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner


def test_exact_od_equivariance():
    svocab = StructuralVocab()
    eps = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=6, hop_range=(2, 4), seed=99)
    s_ids, e_ids, n_ents, lens, _, _ = collate_equivariant(eps, svocab)
    E_max = int(n_ents.max().item())
    for label, model in [
        ("SE-ELR-v1", EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128)),
        ("SE-ELR-v2", DoubleEquivariantLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128)),
    ]:
        model.eval()
        R = model._sample_orthonormal_codes(len(eps), E_max, torch.device("cpu"))
        Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e))
        with torch.no_grad():
            o1 = model(s_ids, e_ids, n_ents, lens, n_loops=6, custom_ent_codes=R)
            o2 = model(s_ids, e_ids, n_ents, lens, n_loops=6, custom_ent_codes=R @ Q.T)
        err = float((o1 - o2).abs().max().item())
        assert err < 1e-4, f"{label} O(d_e) equivariance error too large: {err}"
        print(f"PASS exact O(d_e) equivariance ({label}): max diff = {err:.2e}")


if __name__ == "__main__":
    test_factual_split_disjointness()
    test_entity_pools_disjoint()
    test_paired_length_matching()
    test_exact_od_equivariance()
    print("ALL TESTS PASSED!")
