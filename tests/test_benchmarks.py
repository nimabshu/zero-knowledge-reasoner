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
from zkr.denovo.models_v3 import EquivariantPrefixLM, SEELRv3Reasoner
from zkr.denovo.models_v4 import SEELRv4DoubleEquivariantReasoner
from zkr.denovo.models_v5 import SEELRv5ZeroDilutionReasoner
from zkr.denovo.models_v6 import SEELRv6ZeroOracleReasoner


def test_exact_od_equivariance():
    svocab = StructuralVocab()
    eps = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=6, hop_range=(2, 4), seed=99)
    s_ids, e_ids, n_ents, lens, _, _ = collate_equivariant(eps, svocab)
    E_max = int(n_ents.max().item())
    for label, model in [
        ("SE-ELR-v1", EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128)),
        ("SE-ELR-v2-Causal", DoubleEquivariantLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128, bidirectional=False)),
        ("SE-ELR-v2-Prefix", DoubleEquivariantLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128, bidirectional=True)),
        ("SE-ELR-v3", SEELRv3Reasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128, bidirectional=True)),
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

    lm = EquivariantPrefixLM(len(svocab), ent_token_id=svocab.ent_id, eos_token_id=2, d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128)
    lm_err = lm.verify_equivariance(device="cpu")
    assert lm_err < 1e-4, f"SE-ELR-v3-LM O(d_e) equivariance error too large: {lm_err}"
    print(f"PASS exact O(d_e) equivariance (SE-ELR-v3-LM full sequence): max diff = {lm_err:.2e}")

    v4 = SEELRv4DoubleEquivariantReasoner(n_struct_tokens=16, d_s=64, d_e=24, d_r=12, n_ent_slots=4, n_rel_slots=3, n_heads=4, d_ff=128)
    v4_err = v4.verify_double_equivariance(device="cpu")
    assert v4_err < 1e-4, f"SE-ELR-v4 O(d_e) x O(d_r) equivariance error too large: {v4_err}"
    print(f"PASS exact O(d_e) x O(d_r) double equivariance (SE-ELR-v4): max diff = {v4_err:.2e}")
    # Also verify Eq-qTTT produces finite logits
    s_t = torch.tensor([[1, 2, 3, 4, 2, 3, 4, 5]])
    e_t = torch.tensor([[-1, 0, -1, 1, 1, -1, 2, 0]])
    r_t = torch.tensor([[-1, -1, 0, -1, -1, 1, -1, -1]])
    q_out = v4.forward_with_eq_qttt(s_t, e_t, r_t, torch.tensor([3]), torch.tensor([2]), torch.tensor([8]), n_loops=4, qttt_steps=2)
    assert torch.isfinite(q_out).all(), "SE-ELR-v4 Eq-qTTT produced non-finite logits!"
    print("PASS SE-ELR-v4 Eq-qTTT forward check!")

    v5 = SEELRv5ZeroDilutionReasoner(n_struct_tokens=16, d_s=64, d_e=24, d_r=12, n_ent_slots=4, n_rel_slots=3, n_heads=4, d_ff=128)
    v5_err = v5.verify_triple_equivariance(device="cpu")
    assert v5_err < 1e-4, f"SE-ELR-v5 O(d_e) x O(d_r) equivariance error too large: {v5_err}"
    # Verify dynamic expansion to E_max = 128 > d_e = 24 with exact finite logits
    e_big = torch.arange(128).unsqueeze(0)
    s_big = torch.ones_like(e_big)
    r_big = torch.full_like(e_big, -1)
    v5_out, v5_aux = v5(s_big, e_big, r_big, torch.tensor([128]), torch.tensor([1]), torch.tensor([128]), n_loops=4, return_aux=True)
    assert v5_aux["cur_de"] == 128 and torch.isfinite(v5_out).all(), "SE-ELR-v5 dynamic expansion failed!"
    print(f"PASS exact O(d_e) x O(d_r) equivariance + dynamic d_e=128 expansion (SE-ELR-v5): max diff = {v5_err:.2e}")

    v5_ext = SEELRv5ZeroDilutionReasoner(d_s=64, d_e=24, d_r=8, n_ent_slots=4, n_rel_slots=2, n_heads=4, d_ff=128, ext_in_dim=32)
    v5_ext_err = v5_ext.verify_triple_equivariance(device="cpu")
    assert v5_ext_err < 1e-4, f"SE-ELR-v5 (ext_struct_emb) equivariance error too large: {v5_ext_err}"
    print(f"PASS exact O(d_e) equivariance (Orbital ext_struct_emb SE-ELR-v5): max diff = {v5_ext_err:.2e}")

    v55_sh = SEELRv5ZeroDilutionReasoner(
        n_struct_tokens=16, d_s=64, d_e=24, d_r=12, n_ent_slots=4, n_rel_slots=3, n_heads=4, d_ff=128,
        use_rule_key_salience=True, use_self_halting=True,
    )
    v55_sh_err = v55_sh.verify_triple_equivariance(device="cpu")
    assert v55_sh_err < 1e-4, f"SE-ELR-v5.5 (SelfHalt+RuleKey) equivariance error too large: {v55_sh_err}"
    print(f"PASS exact O(d_e) x O(d_r) equivariance (SE-ELR-v5.5 RuleKey+SelfHalt): max diff = {v55_sh_err:.2e}")

    v55_rh = SEELRv5ZeroDilutionReasoner(
        d_s=64, d_e=24, d_r=8, n_ent_slots=4, n_rel_slots=2, n_heads=4, d_ff=128,
        ext_in_dim=32, use_residual_halt=True, res_halt_tol=0.08,
    )
    v55_rh_err = v55_rh.verify_triple_equivariance(device="cpu")
    assert v55_rh_err < 1e-4, f"SE-ELR-v5.5 (Orbital ResHalt) equivariance error too large: {v55_rh_err}"
    print(f"PASS exact O(d_e) equivariance (Orbital SE-ELR-v5.5 ResHalt): max diff = {v55_rh_err:.2e}")

    v6 = SEELRv6ZeroOracleReasoner(n_struct_tokens=13, d_s=64, d_sym=32, n_slots=4, n_heads=4, d_ff=128)
    v6_err = v6.verify_equivariance(device="cpu")
    assert v6_err < 1e-4, f"SE-ELR-v6 (Zero-Oracle O(d)) equivariance error too large: {v6_err}"
    print(f"PASS exact unified O(d) equivariance (SE-ELR-v6 ZOR-SER): max diff = {v6_err:.2e}")


if __name__ == "__main__":
    test_factual_split_disjointness()
    test_entity_pools_disjoint()
    test_paired_length_matching()
    test_exact_od_equivariance()
    print("ALL TESTS PASSED!")
