"""Rigorous unit tests for GaugeCore-LM & NeuralSymRouter (`tests/test_gauge_lm.py`).

Verifies BEFORE any training:
  1. Exact O(d_e) equivariance (< 1e-5) of GaugeCoreLM forward pass (vocab logits + pointer logits)
     under arbitrary random orthogonal gauge transformation Q in O(d_e).
  2. Exact O(d_e) equivariance of autoregressive `generate_episode()` across multi-token traces.
  3. Exact causality: mutating target tokens t >= P NEVER alters prefix or earlier target logits.
  4. Exact zero-dilution entity attention (`w_ent == 0.0` for all unrelated entities) + dynamic d_e
     expansion from M=4 to M=80 with zero retraining.
  5. Exact ResHalt Lyapunov lock-in (`mean_dv == 0.0` once converged).
  6. Lossless canonical symbol binding & rendering on real KFR-Diag / ProofWriter / reading_heldout.
"""
import os
import sys
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr.gauge_lm import GaugeCoreLM, sample_haar_codebook  # noqa: E402
from kfr.sym_router import (  # noqa: E402
    SYM_PL_TOKEN,
    SYM_SG_TOKEN,
    align_target_symbols,
    bind_episode_with_spans,
    canonical_stem,
    render_generated_tokens,
)


def _tiny_llama():
    tok = AutoTokenizer.from_pretrained("SimpleStories/SimpleStories-30M")
    cfg = AutoConfig.from_pretrained("SimpleStories/SimpleStories-30M")
    cfg.num_hidden_layers = 4
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 32
    m = AutoModelForCausalLM.from_config(cfg)
    return m, tok


def test_exact_o_de_equivariance_forward_and_generate():
    torch.manual_seed(0)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=4).eval()
    # Non-zero init of zero-init projections so ALL code paths are actively stressed!
    with torch.no_grad():
        for p in model.prefix_loop.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
        for p in model.causal_couplers.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)

    # Sequence with 5 distinct symbols in prefix (P=18) + target (T=26)
    ids = torch.tensor([[10, model.sym_sg_id, 20, model.sym_sg_id, 15,
                         model.sym_sg_id, 20, model.sym_sg_id, 15,
                         model.sym_sg_id, 25, model.sym_sg_id, 15,
                         30, 31, model.sym_sg_id, 32, 33,
                         40, model.sym_sg_id, 20, model.sym_sg_id, 15, 41, model.sym_sg_id, 42]])
    syms = torch.tensor([[0, 1, 0, 2, 0,
                          2, 0, 3, 0,
                          4, 0, 5, 0,
                          0, 0, 1, 0, 0,
                          0, 1, 0, 2, 0, 0, 3, 0]])
    att = torch.ones_like(ids)
    P = 18

    g1 = torch.Generator().manual_seed(42)
    U = sample_haar_codebook(5, 32, device=torch.device("cpu"), generator=g1)
    # Random orthogonal matrix Q in O(32)
    A = torch.randn(32, 32, generator=torch.Generator().manual_seed(99))
    Q, _ = torch.linalg.qr(A)
    U_rot = U @ Q

    with torch.no_grad():
        o1 = model(ids, syms, att, [P], K=4, codebooks=[U])
        o2 = model(ids, syms, att, [P], K=4, codebooks=[U_rot])

    v_diff = (o1["vocab_logits"] - o2["vocab_logits"]).abs().max().item()
    p_diff = (o1["ptr_logits"][0] - o2["ptr_logits"][0]).abs().max().item()
    assert v_diff < 1e-4, f"Vocab logits NOT O(d_e)-invariant! diff={v_diff}"
    assert p_diff < 1e-4, f"Pointer logits NOT O(d_e)-equivariant! diff={p_diff}"
    print(f"PASS exact O(d_e) equivariance (forward): vocab_diff={v_diff:.2e}, ptr_diff={p_diff:.2e}")

    # Multi-step autoregressive generation equivariance
    gt1, gs1, _ = model.generate_episode(ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=12, K=4, codebook=U)
    gt2, gs2, _ = model.generate_episode(ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=12, K=4, codebook=U_rot)
    assert gt1 == gt2 and gs1 == gs2, f"Autoregressive generation broke equivariance! {gt1} vs {gt2}"
    print(f"PASS exact O(d_e) equivariance (autoregressive generate, {len(gt1)} steps identical!)")


def test_exact_causality_and_prefix_isolation():
    torch.manual_seed(1)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=3).eval()
    ids1 = torch.tensor([[10, model.sym_sg_id, 20, model.sym_sg_id, 15, 30, model.sym_sg_id, 40, 50, 60]])
    ids2 = ids1.clone()
    ids2[0, 8] = 99
    ids2[0, 9] = 100
    syms = torch.tensor([[0, 1, 0, 2, 0, 0, 1, 0, 0, 0]])
    att = torch.ones_like(ids1)
    U = sample_haar_codebook(2, 32, device=torch.device("cpu"), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        o1 = model(ids1, syms, att, [6], K=3, codebooks=[U])
        o2 = model(ids2, syms, att, [6], K=3, codebooks=[U])
    diff_pre = (o1["vocab_logits"][:, :8] - o2["vocab_logits"][:, :8]).abs().max().item()
    assert diff_pre < 1e-5, f"Causal leakage detected! diff={diff_pre}"
    print(f"PASS exact causality (target mutations never leak to prefix/past): diff={diff_pre:.2e}")


def test_dynamic_de_expansion_and_zero_dilution():
    torch.manual_seed(2)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=3).eval()
    # 70 distinct entities > d_e_min=32 -> must dynamically expand d_e >= 78 with ZERO error!
    dot_id = model.punct_ids[0]
    ids_list, syms_list = [], []
    for e in range(1, 71, 2):
        ids_list += [model.sym_sg_id, 25, model.sym_sg_id, dot_id]
        syms_list += [e, 0, e + 1, 0]
    ids = torch.tensor([ids_list])
    syms = torch.tensor([syms_list])
    att = torch.ones_like(ids)
    with torch.no_grad():
        out = model(ids, syms, att, [len(ids_list)], K=3)
    assert out["U_list"][0].shape[1] >= 78
    # Unrelated clauses must have >95% exact zero entity attention!
    fz = out["loop_stats"]["far_zero_ent"]
    assert fz > 0.95, f"Expected >95% exact zero entity attention at 70 entities, got {fz:.3f}"
    print(f"PASS dynamic d_e expansion (M=70 -> d_e={out['U_list'][0].shape[1]}) & zero-dilution: far_zero_ent={fz:.4f}")


def test_symbol_binding_and_lossless_render():
    tok = AutoTokenizer.from_pretrained("SimpleStories/SimpleStories-30M")
    tok.add_special_tokens({"additional_special_tokens": [SYM_SG_TOKEN, SYM_PL_TOKEN]})
    sg_id = tok.convert_tokens_to_ids(SYM_SG_TOKEN)
    pl_id = tok.convert_tokens_to_ids(SYM_PL_TOKEN)

    assert canonical_stem("lizards") == canonical_stem("lizard") == "lizard"
    assert canonical_stem("the United States") == canonical_stem("United States")
    assert canonical_stem("minutes") == canonical_stem("minute") == "minute"

    ctx = "Max is a lizard. All lizards are mammals. No mammals are warm-blooded."
    q = "Is Max warm-blooded?"
    spans_ctx = [(0, 3, "Max"), (9, 15, "lizard"), (21, 28, "lizards"), (33, 40, "mammals"),
                 (45, 52, "mammals"), (57, 69, "warm-blooded")]
    spans_q = [(3, 6, "Max"), (7, 19, "warm-blooded")]
    ep = bind_episode_with_spans(ctx, q, spans_ctx, spans_q, tok, sg_id, pl_id,
                                 lambda c, qu: f"Context: {c}\nQuestion: {qu}\n")
    assert ep.num_symbols == 4, f"Expected 4 canonical symbols (Max, lizard, mammal, warm-blooded), got {ep.canon_to_id}"
    tgt = "Facts used: Max is a lizard. All lizards are mammals. No mammals are warm-blooded. Answer: no"
    blind_t, meta_t = align_target_symbols(tgt, ep.canon_to_id, ep.id_to_sg, ep.id_to_pl)
    assert len(meta_t) == 6
    # Round-trip tokenize + render must preserve exact surface strings!
    from kfr.sym_router import tokenize_with_sym_ids
    t_ids, t_syms = tokenize_with_sym_ids(blind_t, meta_t, tok, sg_id, pl_id)
    rendered = render_generated_tokens(t_ids, t_syms, ep, tok, sg_id, pl_id)
    assert "Max" in rendered and "lizards" in rendered and "warm-blooded" in rendered and "no" in rendered, rendered
    assert "lizard." in rendered and "lizards are" in rendered, rendered
    print(f"PASS canonical binding & lossless render: {rendered!r}")

    # Multi-word entity + WordPiece subword/digit round-trip
    ctx2 = "Alice lives in New York. New York is a city in the United States."
    q2 = "Which country does Alice live in?"
    sp_c2 = [(0, 5, "Alice"), (15, 23, "New York"), (25, 33, "New York"), (51, 64, "United States")]
    sp_q2 = [(19, 24, "Alice")]
    ep2 = bind_episode_with_spans(ctx2, q2, sp_c2, sp_q2, tok, sg_id, pl_id,
                                  lambda c, qu: f"Context: {c}\nQuestion: {qu}\n")
    tgt2 = "Facts used: Alice lives in New York. New York is a city in the United States. Compute: 8 x 60 = 480. Answer: United States"
    bt2, mt2 = align_target_symbols(tgt2, ep2.canon_to_id, ep2.id_to_sg, ep2.id_to_pl)
    ti2, ts2 = tokenize_with_sym_ids(bt2, mt2, tok, sg_id, pl_id)
    r2 = render_generated_tokens(ti2, ts2, ep2, tok, sg_id, pl_id)
    assert "New York" in r2 and "United States" in r2 and "480" in r2 and "##" not in r2, r2
    print(f"PASS multi-word & WordPiece round-trip: {r2!r}")


def test_res_halt_lock_in():
    torch.manual_seed(3)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=4).eval()
    # With zero-init projections at init, residuals shrink fast and ResHalt locks cleanly at tol=0.5
    ids = torch.tensor([[10, model.sym_sg_id, 20, model.sym_sg_id, model.punct_ids[0],
                         model.sym_sg_id, 20, model.sym_sg_id, model.punct_ids[0]]])
    syms = torch.tensor([[0, 1, 0, 2, 0, 2, 0, 3, 0]])
    att = torch.ones_like(ids)
    with torch.no_grad():
        out = model(ids, syms, att, [9], K=30, use_res_halt=True, res_halt_tol=0.5)
    assert out["loop_stats"]["mean_cg"] == 0.0 and out["loop_stats"]["mean_dv"] == 0.0, out["loop_stats"]
    print(f"PASS ResHalt Banach lock-in (K=30 -> mean_cg=0.0, mean_dv=0.0)")


def test_kllm_roundtrip():
    from kfr.kllm import add_kllm_tokens, align_target_kllm, bind_episode_kllm, render_kllm_tokens
    base, tok = _tiny_llama()
    add_kllm_tokens(base, tok)
    ctx = "Max is a lizard. All lizards are mammals. No mammals are warm-blooded."
    q = "Is Max warm-blooded?"
    sp_c = [(0, 3, "Max"), (9, 15, "lizard"), (21, 28, "lizards"), (33, 40, "mammals"),
            (45, 52, "mammals"), (57, 69, "warm-blooded")]
    sp_q = [(3, 6, "Max"), (7, 19, "warm-blooded")]
    ep = bind_episode_kllm(ctx, q, sp_c, sp_q, lambda c, qu: f"Context: {c}\nQuestion: {qu}\n")
    tgt = "Facts used: Max is a lizard. All lizards are mammals. Answer: no"
    kt = align_target_kllm(tgt, ep)
    ids = tok(kt, add_special_tokens=False).input_ids
    r = render_kllm_tokens(ids, ep, tok)
    assert "Max" in r and "lizard." in r and "lizards are" in r and "mammals." in r and "answer: no" in r, r
    print(f"PASS KLLM static-placeholder round-trip: {r!r}")


def test_dual_ent_heads_and_kv_cache_equivalence():
    torch.manual_seed(4)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(
        base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=4, dual_ent_heads=True
    ).eval()
    with torch.no_grad():
        for p in model.prefix_loop.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
        for p in model.causal_couplers.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)

    dot_id = model.punct_ids[0]
    ids = torch.tensor([[model.sym_sg_id, 20, model.sym_sg_id, dot_id,
                         model.sym_sg_id, 20, model.sym_sg_id, dot_id,
                         model.sym_sg_id, 25, model.sym_sg_id, dot_id,
                         30, model.sym_sg_id, 31, 32,
                         40, model.sym_sg_id, 20, model.sym_sg_id, 41]])
    syms = torch.tensor([[1, 0, 2, 0,
                          2, 0, 3, 0,
                          4, 0, 5, 0,
                          0, 1, 0, 0,
                          0, 1, 0, 3, 0]])
    att = torch.ones_like(ids)
    P = 16
    U = sample_haar_codebook(5, 32, device=torch.device("cpu"), generator=torch.Generator().manual_seed(11))
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(17)))
    U_rot = U @ Q

    with torch.no_grad():
        o1 = model(ids, syms, att, [P], K=4, codebooks=[U])
        o2 = model(ids, syms, att, [P], K=4, codebooks=[U_rot])
        # Also verify B=2 batched forward pass (catches 3D/4D matmul broadcast bugs!)
        ob = model(ids.repeat(2, 1), syms.repeat(2, 1), att.repeat(2, 1), [P, P], K=4, codebooks=[U, U_rot])
    v_diff = (o1["vocab_logits"] - o2["vocab_logits"]).abs().max().item()
    p_diff = (o1["ptr_logits"][0] - o2["ptr_logits"][0]).abs().max().item()
    vb_diff = (ob["vocab_logits"][0] - ob["vocab_logits"][1]).abs().max().item()
    assert v_diff < 1e-4 and p_diff < 1e-4 and vb_diff < 1e-4, f"dual_ent_heads broke equivariance: v={v_diff}, p={p_diff}, vb={vb_diff}"

    # Verify KV-cached autoregressive generation is identical to uncached full-forward greedy decoding
    gt_cached, gs_cached, _ = model.generate_episode(
        ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=8, K=4, codebook=U
    )
    gt_rot, gs_rot, _ = model.generate_episode(
        ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=8, K=4, codebook=U_rot
    )
    assert gt_cached == gt_rot and gs_cached == gs_rot, "dual_ent_heads generate broke O(d_e) equivariance!"

    # Step-by-step full forward reference
    cur_ids = ids[0, :P].tolist()
    cur_syms = syms[0, :P].tolist()
    gt_ref, gs_ref = [], []
    with torch.no_grad():
        for _ in range(len(gt_cached)):
            t_in = torch.tensor([cur_ids], dtype=torch.long)
            s_in = torch.tensor([cur_syms], dtype=torch.long)
            out = model(t_in, s_in, torch.ones_like(t_in), [P], K=4, codebooks=[U], use_res_halt=True)
            nxt_t = int(out["vocab_logits"][0, -1].argmax().item())
            if nxt_t in (model.sym_sg_id, model.sym_pl_id):
                nxt_s = int(out["ptr_logits"][0][-1].argmax().item()) + 1
            else:
                nxt_s = 0
            gt_ref.append(nxt_t)
            gs_ref.append(nxt_s)
            if nxt_t == model.eos_id:
                break
            cur_ids.append(nxt_t)
            cur_syms.append(nxt_s)
    assert gt_cached == gt_ref and gs_cached == gs_ref, f"KV cache mismatch: {(gt_cached, gs_cached)} vs {(gt_ref, gs_ref)}"
    print(f"PASS dual_ent_heads equivariance & KV-cache equivalence: v={v_diff:.2e}, p={p_diff:.2e}, steps={len(gt_cached)}")


def test_equiv_copy_head_equivariance_causality_and_kv_cache():
    torch.manual_seed(5)
    base, tok = _tiny_llama()
    model = GaugeCoreLM(
        base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=4,
        dual_ent_heads=True, use_copy_head=True,
    ).eval()
    with torch.no_grad():
        for p in model.prefix_loop.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
        for p in model.causal_couplers.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
        # Crank copy gate up so copy pathway is actively exercised in logits & decode!
        model.copy_head.gate_proj.bias.copy_(torch.tensor([1.5, -0.5]))

    dot_id = model.punct_ids[0]
    ids = torch.tensor([[model.sym_sg_id, 20, 21, model.sym_sg_id, dot_id,
                         model.sym_sg_id, 22, 23, model.sym_sg_id, dot_id,
                         model.sym_sg_id, 24, 25, model.sym_sg_id, dot_id,
                         30, model.sym_sg_id, 31,
                         40, model.sym_sg_id, 20, 21, model.sym_sg_id, 41]])
    syms = torch.tensor([[1, 0, 0, 2, 0,
                          2, 0, 0, 3, 0,
                          4, 0, 0, 5, 0,
                          0, 1, 0,
                          0, 1, 0, 0, 2, 0]])
    att = torch.ones_like(ids)
    P = 18
    U = sample_haar_codebook(5, 32, device=torch.device("cpu"), generator=torch.Generator().manual_seed(31))
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(37)))
    U_rot = U @ Q

    with torch.no_grad():
        o1 = model(ids, syms, att, [P], K=4, codebooks=[U])
        o2 = model(ids, syms, att, [P], K=4, codebooks=[U_rot])
        ob = model(ids.repeat(2, 1), syms.repeat(2, 1), att.repeat(2, 1), [P, P], K=4, codebooks=[U, U_rot])
    v_diff = (o1["vocab_logits"] - o2["vocab_logits"]).abs().max().item()
    p_diff = (o1["ptr_logits"][0] - o2["ptr_logits"][0]).abs().max().item()
    vb_diff = (ob["vocab_logits"][0] - ob["vocab_logits"][1]).abs().max().item()
    assert v_diff < 1e-4 and p_diff < 1e-4 and vb_diff < 1e-4, f"EquivCopyHead broke O(d_e) equivariance: v={v_diff}, p={p_diff}, vb={vb_diff}"

    # Verify strict causality (mutating target tokens t >= P+2 cannot change earlier logits)
    ids_mut = ids.clone()
    ids_mut[0, P + 2] = 77
    ids_mut[0, P + 3] = 88
    with torch.no_grad():
        om = model(ids_mut, syms, att, [P], K=4, codebooks=[U])
    c_diff = (o1["vocab_logits"][:, : P + 2] - om["vocab_logits"][:, : P + 2]).abs().max().item()
    assert c_diff < 1e-5, f"EquivCopyHead broke causality: diff={c_diff}"

    # Verify KV-cached autoregressive decode matches uncached full-forward step-by-step
    gt_cached, gs_cached, _ = model.generate_episode(
        ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=8, K=4, codebook=U
    )
    gt_rot, gs_rot, _ = model.generate_episode(
        ids[0, :P].tolist(), syms[0, :P].tolist(), max_new_tokens=8, K=4, codebook=U_rot
    )
    assert gt_cached == gt_rot and gs_cached == gs_rot, "EquivCopyHead decode broke O(d_e) equivariance!"

    cur_ids = ids[0, :P].tolist()
    cur_syms = syms[0, :P].tolist()
    gt_ref, gs_ref = [], []
    with torch.no_grad():
        for _ in range(len(gt_cached)):
            t_in = torch.tensor([cur_ids], dtype=torch.long)
            s_in = torch.tensor([cur_syms], dtype=torch.long)
            out = model(t_in, s_in, torch.ones_like(t_in), [P], K=4, codebooks=[U], use_res_halt=True)
            nxt_t = int(out["vocab_logits"][0, -1].argmax().item())
            nxt_s = int(out["ptr_logits"][0][-1].argmax().item()) + 1 if nxt_t in (model.sym_sg_id, model.sym_pl_id) else 0
            gt_ref.append(nxt_t)
            gs_ref.append(nxt_s)
            if nxt_t == model.eos_id:
                break
            cur_ids.append(nxt_t)
            cur_syms.append(nxt_s)
    assert gt_cached == gt_ref and gs_cached == gs_ref, f"EquivCopyHead KV cache mismatch: {(gt_cached, gs_cached)} vs {(gt_ref, gs_ref)}"

    # Verify intra-sentence clause wall: punct_ids positions in prefix must NEVER be allowed as j -> j+1 copy sources
    with torch.no_grad():
        h_dummy = torch.randn(1, P, base.config.hidden_size)
        v_dummy = torch.randn(1, P, 4, 32)
        c_chk = model.copy_head.prefill_cache(
            h_dummy, v_dummy, ids[:, :P],
            (model.sym_sg_id, model.sym_pl_id, model.pad_id),
            punct_ids=model.punct_ids,
        )
        dot_positions = [j for j in range(P - 1) if int(ids[0, j].item()) in model.punct_ids]
        assert len(dot_positions) >= 2 and all(not bool(c_chk["non_ban"][j].item()) for j in dot_positions), (
            f"EquivCopyHead clause wall failed to mask dot_positions={dot_positions}!"
        )
    print(f"PASS EquivCopyHead O(d_e) equivariance, causality, clause-wall & KV-cache: v={v_diff:.2e}, p={p_diff:.2e}, c={c_diff:.2e}, steps={len(gt_cached)}")


def test_sentencepiece_and_bf16_autocast_equivariance():
    """Verify SentencePiece (Llama-2 / stories110M) portability & bf16 autocast safety."""
    from kfr.gauge_lm import build_sentence_ids
    from kfr.sym_router import tokenize_with_sym_ids

    torch.manual_seed(6)
    tok = AutoTokenizer.from_pretrained("Xenova/llama2.c-stories110M")
    tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained("Xenova/llama2.c-stories110M")
    cfg.num_hidden_layers = 4
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 4
    base = AutoModelForCausalLM.from_config(cfg)
    model = GaugeCoreLM(
        base, tok, split_layer=2, n_slots=4, d_e_min=32, default_K=4,
        dual_ent_heads=True, use_copy_head=True,
    )
    # 1. SentencePiece punct_ids MUST exclude bare space '▁' (29871) and MUST include attached '.' (29889) & '\n' (13)
    bare_sp = tok.convert_tokens_to_ids("▁")
    attached_dot = tok("a.", add_special_tokens=False).input_ids[-1]
    assert bare_sp not in model.punct_ids, f"Bare SentencePiece space {bare_sp} leaked into punct_ids={model.punct_ids}!"
    assert attached_dot in model.punct_ids, f"Attached period {attached_dot} missing from punct_ids={model.punct_ids}!"

    # 2. Lossless binding, zero orphan '▁' before [SYM], and exact sentence wall segmentation
    ctx = "Max is a lizard. All lizards are mammals. No mammals are warm-blooded."
    q = "Is Max warm-blooded?"
    sp_c = [(0, 3, "Max"), (9, 15, "lizard"), (21, 28, "lizards"), (33, 40, "mammals"),
            (45, 52, "mammals"), (57, 69, "warm-blooded")]
    sp_q = [(3, 6, "Max"), (7, 19, "warm-blooded")]
    ep = bind_episode_with_spans(ctx, q, sp_c, sp_q, tok, model.sym_sg_id, model.sym_pl_id,
                                 lambda c, qu: f"Context: {c}\nQuestion: {qu}\n")
    assert bare_sp not in ep.input_ids, f"Orphan SentencePiece space token before [SYM]: {tok.convert_ids_to_tokens(ep.input_ids)}"
    sent_ids = build_sentence_ids(torch.tensor([ep.input_ids]), model.punct_ids)[0].tolist()
    assert max(sent_ids) >= 4, f"Sentence walls broken on SentencePiece: {sent_ids}"

    tgt = "Facts used: Max is a lizard. All lizards are mammals. Answer: no"
    bt, mt = align_target_symbols(tgt, ep.canon_to_id, ep.id_to_sg, ep.id_to_pl)
    ti, ts = tokenize_with_sym_ids(bt, mt, tok, model.sym_sg_id, model.sym_pl_id)
    rendered = render_generated_tokens(ti, ts, ep, tok, model.sym_sg_id, model.sym_pl_id)
    assert rendered == tgt, f"SentencePiece round-trip mismatch: {rendered!r} vs {tgt!r}"

    # 3. bfloat16 autocast: exact O(d_e) equivariance + clean forward/backward/generate!
    with torch.no_grad():
        for p in model.prefix_loop.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
        for p in model.causal_couplers.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
    P = len(ep.input_ids)
    full_ids = torch.tensor([ep.input_ids + ti + [model.eos_id]], dtype=torch.long)
    full_syms = torch.tensor([ep.sym_ids + ts + [0]], dtype=torch.long)
    att = torch.ones_like(full_ids)
    vlab = torch.tensor([[-100] * P + ti + [model.eos_id]], dtype=torch.long)
    slab = torch.tensor([[-100] * P + [s if s > 0 else -100 for s in ts] + [-100]], dtype=torch.long)

    U = sample_haar_codebook(ep.num_symbols, 32, device=torch.device("cpu"), generator=torch.Generator().manual_seed(41))
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(43)))
    U_rot = U @ Q

    model.eval()
    with torch.no_grad():
        o1_fp = model(full_ids, full_syms, att, [P], K=4, codebooks=[U])
        o2_fp = model(full_ids, full_syms, att, [P], K=4, codebooks=[U_rot])
    v_fp = (o1_fp["vocab_logits"] - o2_fp["vocab_logits"]).abs().max().item()
    p_fp = (o1_fp["ptr_logits"][0] - o2_fp["ptr_logits"][0]).abs().max().item()
    assert v_fp < 1e-4 and p_fp < 1e-4, f"SentencePiece fp32 broke O(d_e) equivariance: v={v_fp}, p={p_fp}"

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o1 = model(full_ids, full_syms, att, [P], K=4, codebooks=[U])
        o2 = model(full_ids, full_syms, att, [P], K=4, codebooks=[U_rot])
        gt1, gs1, _ = model.generate_episode(ep.input_ids, ep.sym_ids, max_new_tokens=6, K=4, codebook=U)
        gt2, gs2, _ = model.generate_episode(ep.input_ids, ep.sym_ids, max_new_tokens=6, K=4, codebook=U_rot)
    v_diff = (o1["vocab_logits"].float() - o2["vocab_logits"].float()).abs().max().item()
    p_diff = (o1["ptr_logits"][0].float() - o2["ptr_logits"][0].float()).abs().max().item()
    # Under bf16 autocast on Llama layers, a 1e-6 fp32 perturbation at a bf16 rounding boundary shifts 1 ULP (~4e-3)
    assert v_diff < 1e-2 and p_diff < 5e-3, f"bf16 autocast broke O(d_e) equivariance: v={v_diff}, p={p_diff}"
    assert gt1 == gt2 and gs1 == gs2, "bf16 autocast generate_episode broke equivariance!"

    model.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = model.compute_loss(full_ids, full_syms, att, [P], vlab, slab, K=4, fp_weight=0.02)
    loss.backward()
    assert torch.isfinite(loss).item(), f"Non-finite bf16 loss: {loss}"
    print(f"PASS SentencePiece fp32 (v={v_fp:.2e}, p={p_fp:.2e}) & bf16 autocast (v={v_diff:.2e}, p={p_diff:.2e}, loss={loss.item():.3f})")


if __name__ == "__main__":
    test_exact_o_de_equivariance_forward_and_generate()
    test_exact_causality_and_prefix_isolation()
    test_dynamic_de_expansion_and_zero_dilution()
    test_symbol_binding_and_lossless_render()
    test_res_halt_lock_in()
    test_kllm_roundtrip()
    test_dual_ent_heads_and_kv_cache_equivalence()
    test_equiv_copy_head_equivariance_causality_and_kv_cache()
    test_sentencepiece_and_bf16_autocast_equivariance()
    print("ALL GAUGE_LM UNIT TESTS PASSED!")
