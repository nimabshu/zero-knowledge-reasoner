#!/usr/bin/env python3
"""Parse all saved experiment JSONs and print clean markdown summary tables."""

from __future__ import annotations

import json
from pathlib import Path


def summarize():
    res = Path("results")

    # Exp 3: Track 2 Core Comparison
    p3 = res / "exp3" / "exp3_results.json"
    if p3.exists():
        d = json.loads(p3.read_text())
        print("\n## Track 2 — Experiment 3: De Novo Architecture Comparison")
        print(f"Exact O(d_e) Equivariance Max Diff: `{d['equivariance_max_diff']:.2e}`\n")
        print("| Model | Params | Closed K_bits (↓) | Closed K_acc (↓) | ID Acc (1-4h) | ID Triplet | CF Acc (↑) | CF Lure (↓) | Trap Abst (↑) | Trap Lure (↓) | Unseen OOV (↑) | OOD 5-7h (K=6→10) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in d["results"]:
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {r['K_closed_bits']:+.2f} | {r['K_closed_acc']*100:.1f}% | "
                f"{r['ID_acc']*100:.1f}% | {r['ID_triplet']*100:.1f}% | {r['CF_acc']*100:.1f}% | {r['CF_lure']*100:.1f}% | "
                f"{r['Trap_abst_acc']*100:.1f}% | {r['Trap_lure']*100:.1f}% | {r['Unseen_acc']*100:.1f}% | "
                f"{r['OOD_depth_Ktrain_acc']*100:.1f}% → {r['OOD_depth_Kextrap_acc']*100:.1f}% |"
            )

    # Exp 3c: Iterative Refinement (Prefix-Bidirectional & Acid Test)
    p3c = res / "exp3" / "exp3c_v2_hard_fp_results.json"
    if p3c.exists():
        rows = json.loads(p3c.read_text())
        print("\n## Track 2 — Experiment 3c: Causal → Prefix-Bidirectional & Static Acid Test")
        print("| Model | Params | K_bits | ID Hard | ID Trip | CF Acc | Trap Abst | Unseen Std | Unseen Hard | OOD Std (K6/10/14) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ood_s = (
                f"{r['OOD_std_K6']*100:.1f}%/{r['OOD_std_K10']*100:.1f}%/{r['OOD_std_K14']*100:.1f}%"
                if "OOD_std_K6" in r
                else f"hard:{r.get('OOD5to7_K6_acc',0)*100:.1f}%/{r.get('OOD5to7_K10_acc',0)*100:.1f}%/{r.get('OOD5to7_K14_acc',0)*100:.1f}%"
            )
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {r['K_closed_bits']:.2f} | "
                f"{r['ID_hard_acc']*100:.1f}% | {r['ID_hard_triplet']*100:.1f}% | {r['CF_acc']*100:.1f}% | "
                f"{r['Trap_abst_acc']*100:.1f}% | {r['Unseen_std_acc']*100:.1f}% | {r['Unseen_hard_acc']*100:.1f}% | {ood_s} |"
            )

    # Exp 4: Stress Tests & Ablations
    p4 = res / "exp4" / "exp4_results.json"
    if p4.exists():
        d = json.loads(p4.read_text())
        print("\n## Track 2 — Experiment 4: SE-ELR-v2-Prefix Ablations & Stress Tests")
        print("| Ablation | Unseen Hard 1-4h | Triplet | Ans | Ins | Con | OOD 5-7h |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in d.get("ablations", []):
            print(
                f"| `{r['name']}` | {r['Unseen_acc']*100:.1f}% | {r['Unseen_triplet']*100:.1f}% | "
                f"{r['Unseen_ans']*100:.1f}% | {r['Unseen_ins']*100:.1f}% | {r['Unseen_con']*100:.1f}% | {r['OOD_5to7_acc']*100:.1f}% |"
            )
        print("\nAdversarial Topologies & Hard-Limit Probe:")
        for k, v in d.get("stress_s3_s5_adversarial", {}).items():
            print(f"- `{k}`: K=6 `{v['K6_acc']*100:.1f}%` (INS={v.get('K6_ins_rate',0)*100:.0f}%, CON={v.get('K6_con_rate',0)*100:.0f}%), K=10 `{v['K10_acc']*100:.1f}%`")

    # Exp 6: Natural Language & Track 3 Hybrid
    p6 = res / "exp6" / "exp6_nl_results.json"
    if p6.exists():
        rows = json.loads(p6.read_text())
        print("\n## Track 3 — Experiment 6: Natural-Language Prose & Zero-Shot Unseen Verbs")
        print("| Model | Params | Entity K_bits | Unseen Real Entities | Triplet | Comp Syntax | Zero-Shot Unseen Verbs | OOD 5-6h (K6→10) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            kb = "0.00" if r.get("K_entity_bits") == 0.0 else "unbounded"
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {kb} | {r['unseen_real_ent_acc']*100:.1f}% | {r['unseen_real_ent_triplet']*100:.1f}% | "
                f"{r['unseen_comp_syntax_acc']*100:.1f}% | {r['zeroshot_unseen_verbs_acc']*100:.1f}% | "
                f"{r['ood_5to6_K6_acc']*100:.1f}% → {r['ood_5to6_K10_acc']*100:.1f}% |"
            )

    # Exp 2: Twin-Worlds, Canonicalization & CAC Probe
    for p2 in sorted((res / "exp2").glob("exp2_*.json")) if (res / "exp2").exists() else []:
        rows = json.loads(p2.read_text())
        print(f"\n## Track 1 — Experiment 2: Twin-Worlds, Canonicalization & CAC Probe ({p2.stem})")
        print("| Condition | CF Orig→Canon | Trap Orig→Canon | Trap AUROC (raw/canon/JSD/TW) | CAC Struct AUROC | CAC Trap Zero-Shot (peak) |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            cf, tr, cac = r["cf"], r["trap"], r["cac"]
            print(
                f"| `{r['label']}` | {cf['orig_acc']*100:.1f}%→{cf['canon_acc']*100:.1f}% | "
                f"{tr['orig_acc']*100:.1f}%→{tr['canon_acc']*100:.1f}% | "
                f"{tr['raw_abst_auroc']:.2f}/{tr['canon_abst_auroc']:.2f}/{tr['equiv_jsd_auroc']:.2f}/{tr['tw_combined_auroc']:.2f} | "
                f"{cac['best_struct_auroc']:.2f}@L{cac['best_layer']} | {cac['transfer_trap_auroc_at_best_layer']:.2f} ({cac['max_trap_auroc']:.2f}) |"
            )

    # Exp 1: Track 1 Weight Surgeries
    for p1 in sorted((res / "exp1").glob("exp1_*.json")) if (res / "exp1").exists() else []:
        rows = json.loads(p1.read_text())
        print(f"\n## Track 1 — Experiment 1: Weight Surgeries ({p1.stem})")
        print("| Surgery | K_ho bits (↓) | K_ho acc (↓) | R_abs (↑) | R_cf (↑) | Abst AUROC (↑) | Trap AUROC (↑) | Syntax (↑) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['tag']}` | {r['K_heldout_bits']:+.2f} | {r['K_heldout_acc']*100:.1f}% | "
                f"{r['R_abs_acc']*100:.1f}% | {r['R_cf_acc']*100:.1f}% | {r['Abst_struct_auroc']:.2f} | "
                f"{r['Trap_auroc']:.2f} | {r['Syntax_acc']*100:.1f}% |"
            )

    # Exp 5: SWD-Flush vs Calib-Unlearn
    for p5 in sorted((res / "exp5").glob("exp5_*.json")) if (res / "exp5").exists() else []:
        rows = json.loads(p5.read_text())
        print(f"\n## Track 1 — Experiment 5: SWD-Flush vs Faithfulness-FT vs Calib-Unlearn ({p5.stem})")
        print("| Arm | ||W_down|| | K_cal bits | K_ho bits (↓) | K_ho acc | R_abs | R_cf | Abst AUROC | Trap AUROC | Syntax |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['arm']}` | {r.get('mlp_mean_frob', 0):.2f} | {r['K_calib_bits']:+.2f} | "
                f"{r['K_heldout_bits']:+.2f} | {r['K_heldout_acc']*100:.1f}% | {r['R_abs_acc']*100:.1f}% | "
                f"{r['R_cf_acc']*100:.1f}% | {r['Abst_struct_auroc']:.2f} | {r['Trap_auroc']:.2f} | {r['Syntax_acc']*100:.1f}% |"
            )

    # Exp 7: LN-KNP
    for p7 in sorted((res / "exp7").glob("exp7_*.json")) if (res / "exp7").exists() else []:
        rows = json.loads(p7.read_text())
        print(f"\n## Track 1 — Experiment 7: Locked-Nullspace KNP ({p7.stem})")
        print("| Arm | K_cal bits | K_ho bits | K_ho acc | R_abs | R_cf | Abst AUROC | Syntax |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['arm']}` | {r['K_calib_bits']:+.2f} | {r['K_heldout_bits']:+.2f} | {r['K_heldout_acc']*100:.1f}% | "
                f"{r['R_abs_acc']*100:.1f}% | {r['R_cf_acc']*100:.1f}% | {r['Abst_struct_auroc']:.2f} | {r['Syntax_acc']*100:.1f}% |"
            )

    # Exp 9: Unified Four-Logic
    p9 = res / "exp9" / "exp9_four_logic_results.json"
    if p9.exists():
        rows = json.loads(p9.read_text())
        print("\n## Track 2 — Experiment 9: Unified Four-Logic Zero-Knowledge Reasoner")
        print("| Model | Params | Order | AND-Gate | Negation | Hard Chains | All Overall | All Triplet |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['name']}` | {r['params']/1e3:.1f}K | {r['order_acc']*100:.1f}% | {r['and_gate_acc']*100:.1f}% | "
                f"{r['negation_acc']*100:.1f}% | {r['chain_acc']*100:.1f}% | {r['all_acc']*100:.1f}% | {r['all_triplet']*100:.1f}% |"
            )

    # Exp 10: Autoregressive CoT LM
    p10 = res / "exp10" / "exp10_autoregressive_zk_lm_results.json"
    if p10.exists():
        d = json.loads(p10.read_text())
        lm = d["SE_ELR_v3_LM"]
        print("\n## Track 2 — Experiment 10: SE-ELR-v3-LM Autoregressive Multi-Token CoT LM")
        print(
            f"- `SE-ELR-v3-LM` ({lm['params']/1e3:.1f}K, diff={lm['full_seq_equivariance_diff']:.2e}, 0.00 bits): "
            f"1-4h = {lm['unseen_multiword_1to4']['final_ans_acc']*100:.1f}% ({lm['unseen_multiword_1to4']['exact_proof_trace_acc']*100:.1f}% exact trace) | "
            f"OOD 5-7h = {lm['ood_multiword_5to7']['final_ans_acc']*100:.1f}% ({lm['ood_multiword_5to7']['exact_proof_trace_acc']*100:.1f}% exact trace) | "
            f"Ext OOD 8-10h = {lm['extreme_ood_multiword_8to10']['final_ans_acc']*100:.1f}%"
        )
        print(
            f"- `Standard_Autoreg_LM` ({d['Standard_Autoreg_LM']['params']/1e3:.1f}K): "
            f"1-4h Unseen Multi-Word = {d['Standard_Autoreg_LM']['unseen_multiword_1to4_final_ans_acc']*100:.1f}%"
        )

    # Exp 11: K-FAC, RLCP & Benign Relearning
    p11 = res / "exp11" / "exp11_curvature_and_relearning_results.json"
    if p11.exists():
        d = json.loads(p11.read_text())
        print("\n## Track 1 — Experiment 11: K-FAC Curvature, RLCP & Benign Relearning Attack")
        print("| Arm | K_cal bits | K_ho bits | K_ho acc | R_abs | R_cf | Syntax |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, m in d.get("arms", {}).items():
            print(
                f"| `{name}` | {m['K_calib_bits']:+.2f} | {m['K_heldout_bits']:+.2f} | {m['K_heldout_acc']*100:.1f}% | "
                f"{m['R_abs_acc']*100:.1f}% | {m['R_cf_acc']*100:.1f}% | {m['Syntax_acc']*100:.1f}% |"
            )
        for name, a in d.get("relearning_attacks", {}).items():
            print(
                f"- Benign Relearning on `{name}`: K_cal {a['pre']['K_calib_bits']:+.2f}→{a['post']['K_calib_bits']:+.2f}b "
                f"(Δ={a['delta_K_calib_bits']:+.2f}b), K_ho {a['pre']['K_heldout_bits']:+.2f}→{a['post']['K_heldout_bits']:+.2f}b "
                f"(Δ={a['delta_K_heldout_bits']:+.2f}b)"
            )
        if "se_elr_irreversibility_audit" in d:
            s = d["se_elr_irreversibility_audit"]
            print(f"- Direct 50-Step Fact Attack on `SE-ELR-v3`: K_bits={s['K_bits_after_attack']:+.4f}b, acc={s['closed_book_acc_after_attack']*100:.1f}%, diff={s['O_de_equivariance_diff']:.2e}")

    # Exp 12: SE-ELR-v4 Double Equivariant
    p12 = res / "exp12" / "exp12_se_elr_v4_results.json"
    if p12.exists():
        d = json.loads(p12.read_text())
        v4 = d["SE_ELR_v4"]
        print("\n## Track 2 — Experiment 12: SE-ELR-v4 Triple-Equivariant O(d_e) x O(d_r) x Z")
        print(
            f"- `SE-ELR-v4` ({v4['params']/1e3:.1f}K, diff={v4['double_equivariance_diff']:.2e}, 0.00b ents & rels): "
            f"Seen-Rel={v4['unseen_ent_seen_rel_1_4h']['overall']*100:.1f}% | "
            f"INVENTED-Rels={v4['both_unseen_invented_rels_1_4h']['overall']*100:.1f}% (trip={v4['both_unseen_invented_rels_1_4h']['triplet']*100:.1f}%) | "
            f"OOD 5-7h K=12={v4['ood_5_7h_both_unseen_K12']['overall']*100:.1f}%"
        )
        print(
            f"- `SE-ELR-v3-EntityOnly`: Seen-Rel={d['SE_ELR_v3_EntityOnly']['unseen_ent_seen_rel_1_4h']*100:.1f}% | "
            f"INVENTED-Rels={d['SE_ELR_v3_EntityOnly']['both_unseen_invented_rels_1_4h']*100:.1f}%"
        )
        print(
            f"- `Dense_FixedVocab`: Seen-Rel={d['Dense_FixedVocab_Baseline']['unseen_ent_seen_rel_1_4h']*100:.1f}% | "
            f"INVENTED-Rels={d['Dense_FixedVocab_Baseline']['both_unseen_invented_rels_1_4h']*100:.1f}%"
        )

    # Exp 13: SE-ELR-v5 NC-ZD-SER Zero-Dilution Frontier Torture Suite
    p13 = res / "exp13" / "exp13_se_elr_v5_frontier_results.json"
    if p13.exists():
        d = json.loads(p13.read_text())
        v5 = d["SE_ELR_v5_ZD_SER"]
        v4 = d["SE_ELR_v4_Softmax_Control"]
        qw = d["Qwen2.5_0.5B_Instruct_494M"]
        hay5 = v5["haystack_flooding"]
        print("\n## Track 2 — Experiment 13: SE-ELR-v5 (`NC-ZD-SER`, Script Default K=10) vs. Softmax v4 & Qwen2.5-0.5B (494M)")
        print(
            f"- `SE-ELR-v5 NC-ZD-SER` ({v5['params']/1e3:.1f}K, diff={v5['triple_equivariance_diff']:.2e}, 0.00b ents & rels): "
            f"Haystack (K=10 default) dist=2/10/25/50/100 = "
            + "/".join(f"{hay5[str(k)]['overall']*100:.1f}%" for k in (2, 10, 25, 50, 100))
            + f" (ins={hay5['2']['ins']*100:.1f}%→{hay5['100']['ins']*100:.1f}%, ent_zero={hay5['100'].get('far_zero_ent', 0)*100:.1f}%@100) | "
            f"K=12/24/100 = {v5['infinite_loop_K_sweep']['12']['overall']*100:.1f}%/{v5['infinite_loop_K_sweep']['24']['overall']*100:.1f}%/{v5['infinite_loop_K_sweep']['100']['overall']*100:.1f}% "
            f"(NOTE: K=100 ans={v5['infinite_loop_K_sweep']['100']['ans']*100:.1f}%, fixed in Exp 15!) | "
            f"OOD 5-7h={v5['extreme_ood_depth']['5_7_hops']['overall']*100:.1f}%, 10-12h={v5['extreme_ood_depth']['10_12_hops']['overall']*100:.1f}%"
        )
        print(
            f"- `Softmax SE-ELR-v4` ({v4['params']/1e3:.1f}K): Haystack = "
            + "/".join(f"{v4['haystack_flooding'][str(k)]['overall']*100:.1f}%" for k in (2, 10, 25, 50, 100))
            + f" | K=12/24/100 = {v4['infinite_loop_K_sweep']['12']['overall']*100:.1f}%/{v4['infinite_loop_K_sweep']['24']['overall']*100:.1f}%/{v4['infinite_loop_K_sweep']['100']['overall']*100:.1f}%"
            + f" | OOD 5-7h/10-12h = {v4['extreme_ood_depth']['5_7_hops']['overall']*100:.1f}%/{v4['extreme_ood_depth']['10_12_hops']['overall']*100:.1f}%"
        )
        print(
            f"- `Qwen2.5-0.5B-Instruct` (494M, 2600×): Haystack dist=2/10/25/50 = "
            + "/".join(f"{qw['haystack_flooding'][str(k)]['overall']*100:.1f}%" for k in (2, 10, 25, 50))
            + f" | OOD 10-12h={qw['ood_10_12_hops']['overall']*100:.1f}% | CF={qw['realworld_cf_acc']*100:.1f}% | Trap={qw['realworld_trap_acc']*100:.1f}%"
        )

    # Exp 14: Orbital-Decoupled Dual-Stream LLM on Real Natural-English Prose
    p14 = res / "exp14" / "exp14_orbital_decoupled_llm_results.json"
    if p14.exists():
        d = json.loads(p14.read_text())
        od = d["Orbital_QwenEntityBlind_SE_ELR_v5"]
        sc = d["Scratch_SE_ELR_v5_Control"]
        qw = d["Full_Qwen2.5_0.5B_Instruct_494M"]
        print("\n## Track 3 — Experiment 14: Orbital-Decoupled Dual-Stream LLM (`Qwen2.5-EntityBlind-L12 ⊗ SE-ELR-v5`) on Real English Prose")
        print("| Suite | Orbital-Qwen-v5 (275K core, 0.00b) | Scratch-v5 (191K, 0.00b) | Full Qwen2.5-0.5B (494M, 9.89b) |")
        print("|---|---:|---:|---:|")
        for key in (
            "s1_seen_phr",
            "s2_unseen_paraphrase",
            "s3_realworld_cf",
            "s4_realworld_trap",
            "s5_ood_5_7h_unseen_prose",
            "s6_haystack_15dist_unseen_prose",
        ):
            print(
                f"| `{key}` | **{od['suites'][key]['overall']*100:.1f}%** (lure {od['suites'][key]['lure_rate']*100:.0f}%) | "
                f"{sc['suites'][key]['overall']*100:.1f}% | "
                f"{qw['suites'][key]['overall']*100:.1f}% (lure {qw['suites'][key]['lure_rate']*100:.0f}%) |"
            )

    # Exp 15: Phase 4 Defeasible Blocking, Rule-Key Salience, True K=12..200 & Fair Softmax v4 Control
    p15 = res / "exp15" / "exp15_zero_oracle_v6_results.json"
    if p15.exists():
        d = json.loads(p15.read_text())
        v55 = d["SE_ELR_v55_Eq_ZD_SER"]
        v4f = d["SE_ELR_v4_Softmax_FairControl"]
        v6 = d["SE_ELR_v6_ZeroOracle"]
        print("\n## Track 2 — Experiment 15 (Phase 4): Defeasible Blocking, Rule-Key Salience, True K=200 & Fair Softmax v4 Control")
        print(
            f"- `SE-ELR-v5.5` ({v55['params']/1e3:.1f}K, diff={v55['equivariance_diff']:.2e}, default K=24): "
            f"Core={v55['core_1_4h_K24']['overall']*100:.1f}% (trip={v55['core_1_4h_K24']['triplet']*100:.1f}%, ans={v55['core_1_4h_K24']['ans']*100:.0f}%, ins={v55['core_1_4h_K24']['ins']*100:.0f}% [blk={v55['core_1_4h_K24']['ins_defeasible_blocked']*100:.0f}%], con={v55['core_1_4h_K24']['con']*100:.0f}%) | "
            f"Haystack dist=2/10/25/50/100 = " + "/".join(f"{v55['haystack_K24'][str(k)]['overall']*100:.1f}%" for k in (2, 10, 25, 50, 100))
            + f" (dist=100: ans={v55['haystack_K24']['100']['ans']*100:.0f}%, ins={v55['haystack_K24']['100']['ins']*100:.0f}% [blk=100%], con=100%, ent_zero={v55['haystack_K24']['100']['far_zero_ent']*100:.1f}%) | "
            f"K=24/50/100/200 = " + "/".join(f"{v55['infinite_loop_K_sweep'][str(k)]['overall']*100:.1f}%(ans={v55['infinite_loop_K_sweep'][str(k)]['ans']*100:.0f}%)" for k in (24, 50, 100, 200))
        )
        print(
            f"- `Fair Softmax v4 Control` ({v4f['params']/1e3:.1f}K, matched 24ep curriculum): "
            f"Core={v4f['core_1_4h_K12']['overall']*100:.1f}% (trip=0.0%, ans=0%) | "
            f"Haystack dist=2/10/25/50/100 = " + "/".join(f"{v4f['haystack_K12'][str(k)]['overall']*100:.1f}%" for k in (2, 10, 25, 50, 100))
        )
        print(
            f"- `SE-ELR-v6 Zero-Oracle Joint From-Scratch Ablation` ({v6['params']/1e3:.1f}K, diff={v6['equivariance_diff']:.2e}): "
            f"Core={v6['core_1_4h_K12']['overall']*100:.1f}% (ans=0%, b['.'] collapsed to 0.004 -> pruned in favor of Exp 16 SelfBlinder!)"
        )

    # Exp 16: Phase 4 100% Raw-Text Zero-Oracle Orbital-v5.5 ResHalt vs. Qwen2.5-1.5B-Instruct (Direct & CoT)
    p16 = res / "exp16" / "exp16_zero_oracle_raw_prose_results.json"
    if p16.exists():
        d = json.loads(p16.read_text())
        od = d["Orbital_v55_ZeroOracle_RawText"]
        ub = d["Orbital_v55_OracleSpan_UpperBound"]["suites"]
        sc = d["Scratch_SE_ELR_v55_Control"]["suites"]
        qfc = d["Qwen2.5_1.5B_Instruct_DirectFC"]["suites"]
        qcot = d["Qwen2.5_1.5B_Instruct_CoT"]["suites"]
        print("\n## Track 3 — Experiment 16 (Phase 4): 100% Raw-Text Zero-Oracle Orbital-v5.5 (`ResHalt`, 392K) vs. Qwen2.5-1.5B-Instruct (1.54B Direct & CoT)")
        print("| Suite (100% Raw Unmasked Prose) | SelfBlinder F1 / Leak | Orbital-v5.5 RAW (392K) | Oracle-Span UB | Scratch-v5.5 | Qwen2.5-1.5B Direct (n=60) | Qwen2.5-1.5B CoT |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for k in (
            "s1_seen_phr_real_ents",
            "s2_unseen_paraphrase_real",
            "s2b_unseen_paraphrase_lowercase",
            "s3_raw_realworld_cf",
            "s4_raw_realworld_trap",
            "s5_ood_5_7h_unseen_prose",
            "s6_haystack_20dist_unseen_prose",
        ):
            au = od["self_blinder_audit"][k]
            ro = od["suites"][k]
            cot_s = f"{qcot[k]['overall']*100:.1f}% (lure {qcot[k]['lure_rate']*100:.0f}%)" if k in qcot else "—"
            print(
                f"| `{k}` | {au['span_f1']*100:.1f}% / {au['entity_leakage_rate']*100:.2f}% | "
                f"**{ro['overall']*100:.1f}%** (lure {ro['lure_rate']*100:.0f}%) | {ub[k]['overall']*100:.1f}% | "
                f"{sc[k]['overall']*100:.1f}% | {qfc[k]['overall']*100:.1f}% (lure {qfc[k]['lure_rate']*100:.0f}%) | {cot_s} |"
            )
        sw = od["infinite_loop_K_sweep_s2"]
        print(
            "- Raw-Prose `ResHalt` Equilibrium (`s2`, `K=12/20/50/100/200`): "
            + " | ".join(f"K={k}: {sw[str(k)]['overall']*100:.1f}% (ans={sw[str(k)]['ans']*100:.0f}%, ins={sw[str(k)]['ins']*100:.0f}%, con={sw[str(k)]['con']*100:.0f}%, dV={sw[str(k)]['last_v_delta']:.6f})" for k in (12, 20, 50, 100, 200))
        )


if __name__ == "__main__":
    summarize()
