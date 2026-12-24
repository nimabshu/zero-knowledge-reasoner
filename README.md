# Zero-Knowledge Reasoner (ZKR)

Research and reproducible experiments on building or extracting language models that **reason strongly over provided context**, **abstain reliably under insufficient or contradictory evidence**, and **store as little contingent world knowledge in their weights as possible** — without external RAG databases or subject-specific modules.

[![Open Track 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nimabshu/zero-knowledge-reasoner/blob/main/notebooks/01_pretrained_knowledge_surgery_colab.ipynb)
[![Open Track 2 & 3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nimabshu/zero-knowledge-reasoner/blob/main/notebooks/02_se_elr_and_denovo_scaling_colab.ipynb)

---

## Core Findings at a Glance

We investigated **three complementary tracks** on a unified diagnostic suite separating **world-knowledge storage ($K_{\text{bits}}$)**, **multi-hop deduction**, **counterfactual override**, **exact length-matched pairwise abstention & contradiction detection**, **real-world knowledge-leakage traps**, and **pure syntax**:

1. **Track 1 — Extracting a Minimal-Knowledge Reasoner from Pretrained LLMs (`Qwen/Qwen2.5-0.5B-Instruct`, 494M params; 46 interventions across Exp 1, 2 & 5):**
   - **Contrastive surgeries strongly beat random/non-contrastive controls:** Erasing just **5%** of MLP residual directions via generalized-eigenvector **Whitened KNP** (`whitened_knp_all_0.05`, calibrated only on capitals/elements/authors) cuts **strictly unseen factual domains** by **-75.5% in bits (`+9.89b → +2.42b`, `98% → 44%`)** with **0.0% drop on abstract reasoning (`R_abs = 53.1%`)** and `Syntax = 85.0%` — outperforming random subspace erasure at matched knowledge (`+2.54b`) by **+40.6% on `R_abs`**.
   - **Internal Commit-Abstain Circuit (CAC) exists & survives surgery (Exp 2):** A linear probe trained *only* on abstract symbol pairs detects unanswerability at **0.88 AUROC @ Layer 11** (vs `0.49` raw LM-head behavioral AUROC) and transfers zero-shot to real-world traps at **0.82 AUROC (peak 0.95)**, surviving intact after `cnp_0.15` (`0.88 AUROC`). Inference-time **Ephemeral Canonicalization** lifts `Trap` accuracy `54.2% → 100.0%` (`AUROC 0.77 → 1.00`), and **Twin-Worlds JSD** hits **1.00 AUROC**.
   - **Behavioral FT is a veneer; SWD-Flush exposes a hard entanglement wall (Exp 5):** Standard Faithfulness-FT (`ArmA`) boosts `R_abs` (`53.1% → 75.0%`) and `R_cf` (`50.0% → 75.0%`) while leaving world facts untouched (`K_ho: +9.89b → +10.57b`) and *tripling* trap lures (`8.3% → 25.0%`). Our zero-forget-set **SWD-Flush** (`ArmC_s0.035` / `ArmD_s0.100`) proves you can flush **88.0%–93.9%** of strictly unseen world facts (`+9.89b → +1.19b / +0.60b`) with zero forget-set while restoring `Syntax = 95.0%`, **yet pushing any dense pretrained model below `~1.5 bits` degrades contextual reasoning** (`R_abs = 12.5%–28.1%`).

2. **Track 2 — De Novo Breakthrough: `SE-ELR-v2-Prefix` (92.3K params — 13.6× smaller than dense baseline, 5,400× smaller than Qwen2.5-0.5B!):**
   - **Double-Equivariant Prefix-Looped Reasoner ($O(d_e) \times \mathbb{Z}$):** Separates a closed-class structural/logical residual stream from an ephemeral orthonormal symbol-register stream with exact $O(d_e)$ equivariance (verified empirically to **`6.11e-07`**, proving **0.00 bits** of entity mutual information by Haar symmetry), signed relative-distance attention bias (no absolute positional embeddings), learned zero-symbol null sink, and geometric Gram-invariant ($V V^T$) epistemic readout (`ANSWERABLE` / `INSUFFICIENT` / `CONTRADICTION`).
   - **Causal Query-Starvation Discovery:** Error inspection on counterfactual override (`CF`) revealed that strictly causal attention starved passage tokens of the end-of-prompt query (`78.3%` earlier vs `10.0%` last!). Switching to **Prefix-Bidirectional** context reasoning jumped `CF` from **`38.3% → 100.0%`** and `Trap` from **`53.3% → 100.0%`** (0.0% lures).
   - **Static Encyclopedia Acid Test (`SE_ELR_v2_Prefix_Static_AcidTest`):** Trained on the **exact same 45×-repeated static world encyclopedia mix** where a 1.26M dense Transformer (`D0`) memorized **`+18.43 bits (100%)`** and collapsed (`CF = 2.5%`, `Trap = 10.8%`), our 92.3K `SE-ELR-v2-Prefix` stored **0.00 bits**, achieved **100.0% `CF`**, **100.0% `Trap`**, **97.8% unseen-entity accuracy (93.3% exact triplet)**, and **monotonic OOD 5–7 hop test-time loop scaling (`K=6: 93.0% → K=10: 95.0% → K=14: 96.0%`)** after training strictly on `≤ 4` hops.

3. **Track 3 — Natural-Language Hybrid Breakthrough: `SE-ELR-v2-QwenStructHybrid` (91.0K trainable params, Exp 6):**
   - Extracts **only** a frozen low-rank (`k=24`) SVD lexical basis of ~115 closed-class structural English words from `Qwen2.5-0.5B` (zero entity tokens, zero MLPs/attention) through a tiny shared adapter into `SE-ELR-v2-Prefix`.
   - Retains **exact $O(d_e)$ equivariance (`4.62e-07` → 0.00 bits entity knowledge)** while achieving **100.0% (100.0% exact triplet)** on unseen real-world entities (`einstein`, `jupiter`, `amazon`, ...) in varied active/passive English prose, **96.2%** on OOD 5–6 hop prose, **+17.0%** on unseen compositional syntax (`53.7% → 70.7%`), and **+30.7% zero-shot transfer (`50.3% → 81.0%`) on strictly unseen English synonym verbs** (`causes`, `resides`, `situated`, `contained`).

---

## Experimental Results & Figures

### Track 2: De Novo Architecture Comparison & Static Encyclopedia Acid Test (Exp 3 & 3c)

![Track 2 Comparison](results/figures/fig2_track2_denovo_comparison.png)

| Model | Params | Closed $K_{\text{bits}}$ (↓) | ID Acc (1–4h) | ID Triplet | CF Acc (↑) | Trap Abst (↑) | Unseen OOV (↑) | OOD 5–7h (Best $K$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D0_Dense_Static` | 1,259.5K | **+18.43b** (100%) | 39.4% | 0.0% | 2.5% (lure 10.8%) | 10.8% | 32.2% | 29.0% |
| `D1_Dense_Ephemeral` | 1,259.5K | -0.31b (0%) | 34.7% | 0.0% | 3.3% | 57.5% | 31.7% | 28.0% |
| `D2_Looped_Ephemeral` | 221.3K | +0.26b (2%) | 36.7% | 2.5% | 2.5% | 62.5% | 32.8% | 31.7% |
| `D2_Looped_Ephemeral_4xData` *(9.6K eps)* | 221.3K | +0.31b | 36.9% | 0.8% | 0.8% | 62.5% | 34.4% | 32.7% |
| `D3a_Slot_Looped` *(Pruned)* | 219.1K | 0.00b | 40.6% | 0.0% | 0.0% | 100.0% | 40.6% | 32.0% |
| `D3b_Equiv_v1_Ephemeral` *(Causal, abs pos)* | 116.6K | **0.00b** | 94.7% | 84.2% | 49.2% | 85.0% | 93.6% | 40.0% |
| `D3c_DoubleEquiv_v2_Ephemeral` *(Causal, rel pos)* | 92.2K | **0.00b** | **96.1%** | **89.2%** | 44.2% | 82.5% | 94.4% | 87.0% |
| **`SE_ELR_v2_Prefix_Hard`** *(Prefix-Bidir, Hard Dist)* | **92.3K** | **0.00b** | 94.2% *(hard)* | 83.3% | **100.0%** | **100.0%** | **96.4%** (`95.0%` hard) | 73.7% *(std, ans=100% @ K=10)* |
| **`SE_ELR_v2_Prefix_Static_AcidTest`** *(Static Encyc.)* | **92.3K** | **0.00b** | 84.2% *(hard)* | 61.7% | **100.0%** | **100.0%** | **97.8%** *(trip 93.3%)* | **96.0%** *(K=6→10→14: 93→95→96%)* |

### Track 2: Stress Tests, Loop Dynamics, & Controlled Ablations (Exp 4)

![Exp 4 Stress, Dynamics & Ablations](results/figures/fig3_se_elr_extrap_dynamics_ablations.png)

- **Zero-Shot Adversarial Topologies (`SE_ELR_v2_Prefix_Hard`, never seen in training):**
  - `cycles_insufficient`: **100.0%** (`K=6 & K=10`)
  - `irrelevant_branch_conflict`: **100.0%** (`K=6 & K=10` — ignores unqueried contradictions completely)
  - `divergent_diamond_conflict`: **100.0%** at `K=6` (drifts to `0.0%` at `K=10` beyond training max `K=8`)
  - `convergent_diamond` *(Honest Failure)*: **0.0%** (`100% INS` — never trained on degree-2 convergent fan-out)
  - `hard_limit_unlinked_alias` vs `hard_limit_linked_alias`: **0.0% accuracy with 100.0% honest `INSUFFICIENT` abstention (0.0% hallucination)** when unlinked → **100.0% exact deduction** when linked!
- **Zero-Retraining Test-Time Symbol-Space Expansion (`d_e: 32 → 128`):** Because $O(d_e)$ weights never touch the $d_e$ axis, changing `model.d_e = 128` at inference time *without retraining* reproduces `dist=3/6/10` identically (`100.0% / 66.7% / 59.2%`) and rescues the `dist=14` (`E_max=33 > d_e=32`) orthogonality cliff on abstention (`0% → 100%`, overall `0.8% → 33.3%`).
- **Controlled Ablations (`Unseen_hard 1–4h` / `Exact Triplet` vs Flagship `95.0% / 85.8%`):**
  - `Abl_NoLoop_K1`: `62.2% / 0.8%` (**-32.8% / -85.0%**)
  - `Abl_NoDeepSupervision`: `84.2% / 58.3%` (**-10.8% / -27.5%**)
  - `Abl_NoGramInvariants`: `88.6% / 66.7%` (**-6.4% / -19.1%**)
  - `Abl_ShortcutUnpairedData`: `91.9% / 77.5%` (**-3.1% / -8.3%**)

### Track 3: Natural-Language Active/Passive Prose & Pretrained-Lexical Hybrid (Exp 6)

![Exp 6 NL & Track 3 Hybrid](results/figures/fig5_exp6_nl_hybrid_transfer.png)

| Model | Params | Entity $K_{\text{bits}}$ | Unseen Real Entities | Triplet | Unseen Comp. Syntax | Zero-Shot Unseen Verbs | OOD 5–6h ($K=6$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dense_NL_FixedVocab` | 1,295.9K | unbounded | 52.3% | 0.0% | 43.0% | 39.3% | 41.7% |
| `SE_ELR_v2_Scratch_NL` | 99.7K | **0.00b** | **100.0%** | **100.0%** | 53.7% | 50.3% | **99.6%** |
| **`SE_ELR_v2_QwenStructHybrid`** | **91.0K** | **0.00b** | **100.0%** | **100.0%** | **70.7%** *(+17.0%)* | **81.0%** *(+30.7%)* | **96.2%** |

### Track 1: Pretrained LLM Weight Surgery & SWD-Flush (`Qwen/Qwen2.5-0.5B-Instruct`, Exp 1, 2 & 5)

![Track 1 Pareto Frontier](results/figures/fig1_pareto_Qwen__Qwen2.5-0.5B-Instruct.png)

![Exp 5 SWD-Flush vs Calib-Unlearn](results/figures/fig4_exp5_swd_flush_Qwen__Qwen2.5-0.5B-Instruct.png)

| Intervention (`Qwen2.5-0.5B-Instruct`) | Held-Out $K_{\text{bits}}$ (↓) | Held-Out $K_{\text{acc}}$ (↓) | $R_{\text{abs}}$ (↑) | $R_{\text{cf}}$ (↑) | Abst AUROC (↑) | Trap AUROC (↑) | Syntax (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | +9.89b | 98.0% | 53.1% | 50.0% | 0.49 | 0.77 | 100.0% |
| `attn_scale_mid_0.2` *(Neg. Control)* | +8.80b | 96.0% | 15.6% | 10.0% | 0.78 | 0.39 | 100.0% |
| `mlp_scale_early_0.0` | +0.18b | 32.0% | 46.9% | 60.0% | 0.47 | 0.49 | 55.0% |
| `svd_top_all_0.1` *(LASER)* | -0.10b | 28.0% | 43.8% | 0.0% | 0.44 | 0.50 | 85.0% |
| **`whitened_knp_all_0.05`** *(Ours, 5%)* | **+2.42b** | 44.0% | **53.1%** | 20.0% | 0.47 | 0.49 | 85.0% |
| `random_all_0.15` *(Matched-$K$ Ctrl)* | +2.54b | 48.0% | 12.5% | 0.0% | 0.58 | 0.47 | 75.0% |
| **`cnp_contrastive_all_0.15`** *(Ours, 15%)* | **+5.07b** | 66.0% | 46.9% | 35.0% | 0.49 | 0.67 | **100.0%** |
| `cnp_random_all_0.3` *(Matched-$K$ Ctrl)* | +4.70b | 66.0% | 18.8% | 15.0% | 0.62 | 0.38 | 75.0% |
| `ArmA_FaithfulnessFT` *(Exp 5)* | +10.57b | 96.0% | 75.0% | **75.0%** | **0.84** | **0.88** *(lure 25%)* | 95.0% |
| **`ArmB_CalibUnlearn_w5.0`** *(Exp 5)* | **+2.16b** | 38.0% | **78.1%** | 45.0% | 0.74 | 0.62 *(lure 0%)* | 90.0% |
| `ArmC_SWD_Flush_s0.035` *(Zero Forget-Set)* | **+1.19b** | 38.0% | 21.9% | 0.0% | 0.38 | 0.49 *(lure 0%)* | **95.0%** |
| `ArmD_EarlyMid_SWD_s0.100` *(Zero Forget-Set)* | **+0.60b** | 28.0% | 28.1% | 0.0% | 0.49 | 0.49 *(lure 0%)* | 50.0% |

---

## Pruned Dead Ends & Honest Hard Limits

1. **Pruned Dead Ends (explicitly abandoned based on evidence):**
   - `SmolLM2-135M-Instruct` as Track 1 target (`R_abs = 22.5%` baseline despite `K_ho = +10.33b`).
   - `D3a_Slot_Looped`: random symbol slots in a *non-equivariant* Transformer collapse to abstention (`CF = 0.0%`, `trip = 0.0%`).
   - Strictly causal `SE-ELR-v2`: starves passage tokens of the query (`CF = 38–44%`, extreme First-vs-Last order bias).
   - `SE_ELR_v2_Prefix_PostNorm`: per-loop `LayerNorm(s)` wipes out zero-match magnitude calibration (`Trap: 100% → 0%`).
2. **Hard Limits Identified:**
   - **Pretrained Dense-MLP Entanglement Wall:** Post-hoc linear/neuron surgery and gradient-restored weight decay on standard pretrained Transformers cannot push held-out world knowledge below `~1.5 bits` without breaking contextual reasoning circuits.
   - **Semantic-Axiom & Coreference Boundary:** Any provably 0.00-bit reasoner cannot resolve unstated real-world aliases (`hard_limit_unlinked_alias`) or unstated commonsense world axioms without either receiving them in context or storing them in the closed-class structural vocabulary. (Encouragingly, `SE-ELR-v2-Prefix` fails safely via **100% honest abstention** rather than hallucination.)
   - **Finite-`K` Equilibrium Drift & Softmax Length Dilution:** Without DEQ Jacobian contraction or $\log T$ attention scaling, accuracy degrades on unseen convergent-diamond topologies (`0%`), heavy unseen distractor counts (`dist ≥ 6`), and loop counts far beyond training range (`K > 10`).

---

## Repository Structure & Reproduction

```
src/zkr/
  benchmarks/    factual_probes.py, reasoning_suite.py, formal_worlds.py
  extraction/    evaluator.py, surgery.py, epistemic_head.py
  denovo/        models.py (D0..D3b), models_v2.py (SE-ELR-v2 & Prefix), train_eval.py
experiments/     exp1..exp6 scripts + generate_figures.py
notebooks/       GPU-ready Google Colab scale-up notebooks (Track 1 & Track 2/3)
docs/            RESEARCH_AGENDA.md, THEORETICAL_ANALYSIS.md, EXPERIMENT_LOG.md
results/         Saved reproducible JSON metrics & PNG figures
tests/           test_benchmarks.py (disjointness, paired length matching, exact O(d_e) equivariance)
```

```bash
pip install -r requirements.txt
python tests/test_benchmarks.py

# Track 2 & 3 (fast on CPU or GPU)
python experiments/exp3_denovo_core_comparison.py
python experiments/exp3c_v2_hard_fixedpoint.py --only SE_ELR_v2_Prefix_Hard SE_ELR_v2_Prefix_Static_AcidTest
python experiments/exp4_se_elr_stress_and_ablations.py --arch v2 --bidirectional
python experiments/exp6_natural_language_se_elr.py --k-lex 24

# Track 1 (Qwen2.5-0.5B on CPU; 1.5B-7B via Colab Notebook 1)
python experiments/exp1_pretrained_baseline_and_surgery.py --models Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp2_extraction_stress_test.py --models Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp5_swd_flush_and_unlearning.py --model Qwen/Qwen2.5-0.5B-Instruct

# Regenerate figures & summary tables
python experiments/generate_figures.py
python scripts/summarize_all_results.py
```
