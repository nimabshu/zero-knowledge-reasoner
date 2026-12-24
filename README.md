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
| `LN_KNP_0.05` / `LN_KNP_0.15` *(Exp 7)* | +2.12b / **-0.19b** | 46% / 26% | 43.8% / 18.8% | 5% / 0% | 0.75 / 0.49 | 0.49 / 0.55 | 85% / 60% |
| `KFAC_All24_Top65%` *(Exp 11, Paper #9)* | **-0.75b** | 12.0% | **53.1%** | 25.0% | 0.49 | 0.52 | 45.0% |
| `RLCP_GRL20_CalibUnlearn` *(Exp 11, Paper #2)* | +3.04b *(cal +0.04b)* | 40.0% | 59.4% | 35.0% | 0.74 | 0.31 | 90.0% |
| **`RLCP_GRL20 + 12-Step Benign Relearn`** *(Papers #3/#8)* | **+4.35b (+1.31b rebound!)** | **56.0% (+16%!)** | 53.1% | 40.0% | 0.74 | 0.40 | 95.0% |

---

## Phase 2 Frontier Advances & 12-Paper Literature Synthesis (Exp 7–12)

See [docs/LITERATURE_SYNTHESIS.md](docs/LITERATURE_SYNTHESIS.md) for our equation-level synthesis of 12 closely related 2023–2026 papers (*Names Don't Matter*, *Digital Metabolism / RLCP*, *Benign Relearning*, *To See the Unseen*, *KLLMs*, *Twin Worlds*, *Double Equivariance*, *Unlearning Isn't Deletion*, *Loss Curvature Spectrum*, *LMLM*, *qTTT*, and *Looped Transformers Survey*) and how they directly informed **Exp 7–12**:

### Phase 2 Core Advances: Coherence Geometry (`SE-ELR-v3`), Unified 4-Logic Core, & Autoregressive Multi-Token CoT LM (`SE-ELR-v3-LM`, Exp 8–10)

![Phase 2 Exp 8-10](results/figures/fig6_phase2_exp8_9_10.png)

- **Exp 8 (`SE-ELR-v3`, `104.7K` params, `0.00 bits`, $O(d_e)$ diff `7.15e-07`):** Adding the exact $O(d_e)$-invariant **Coherence Ratio $\rho = \|\sum_j w_{ij} V_j\|_2 / (\sum_j w_{ij}\|V_j\|_2 + \epsilon)$** + Log-Length Scalable Softmax (`SSMax`) fixed `convergent_diamond` **`0.0% → 100.0%`** alongside `divergent_diamond_conflict = 100.0%` & `cycles_insufficient = 100.0%`, and jumped heavy distractor flooding (`dist=6: 66.7% → 85.8%`, `dist=14: 0.8% → 64.2% [+63.4%]`).
- **Exp 9 (Unified 4-Logic Zero-Knowledge Core, `104.7K` vs `1.26M` Dense):** One single `104.7K` `SE-ELR-v3` model trained jointly across 4 distinct formal logics achieved **`92.0%` overall / `78.8%` exact triplet** on unseen entities (`Strict Ordering & Cycles: 100.0%`, `Conjunctive AND-Gates: 100.0%`, `Disjunctive Negation: 92.0%`, `Hard Competing Chains: 81.3%`) vs. **`41.0% / 0.0%` triplet** for a 12× larger Dense Transformer.
- **Exp 10 (`SE-ELR-v3-LM` Autoregressive Multi-Token CoT LM, `106.4K` params, full-sequence $O(d_e)$ diff `5.07e-07` → `0.00 bits` across EVERY generated token!):** Equipped with a zero-dictionary multi-word entity span router (`Marie Curie`, `Mount Everest`, `Solar System`...) and joint `[Closed-Class English || Dynamic O(d_e) Entity Pointer]` head, trained strictly on 1–4 hops with synthetic names, it achieved **`100.0%` final answer & `100.0%` exact multi-token proof traces on 1–4 hops** (vs. **`11.1%`** for a 1.29M standard Causal LM) and **`90.4%` final answer / `89.6%` exact proof traces on OOD 5–7 hops** over 100% unseen multi-word real entities.

### Track 1 K-FAC Curvature Editing & Benign Relearning Reversibility Audit (Exp 11 — Papers #2, #3, #8, #9)

![Exp 11 K-FAC & Benign Relearning](results/figures/fig7_exp11_kfac_relearning_audit.png)

- **Unsupervised K-FAC Curvature Editing (Paper #9, ZERO factual probes):** Replicated Paper #9 §6.2's exact frequency split (`KFAC_TwoSided_Late20-23_e60`: high-frequency capitals barely dropped `-3%` to `-8%` while authors/science history dropped `-52%` to `-60%`). Full-layer `KFAC_All24_Top65%` erased `K_ho` to `-0.75b (12%)` with `0%` drop on `R_abs (53.1%)` yet still collapsed `Syntax` to `45%` — the **5th independent confirmation** of the dense-MLP entanglement wall.
- **Benign Relearning ("Memory Jogging") vs. Mathematical Irreversibility (Papers #2, #3, #8):** While `RLCP` (`GRL20 + CalibUnlearn`) pushed `calib` facts to `+0.04b`, just **12 steps of purely benign non-overlapping English text** immediately jogged strictly held-out factual memory back up by **`+1.31 bits` (`+3.04b → +4.35b`, `40.0% → 56.0%`)**. By contrast, subjecting `SE-ELR-v3` to **50 steps of DIRECT supervised closed-book fact memorization** left it at **`K_bits = -0.0030b` (`25.5%` vs `25.0%` chance, $O(d_e)$ diff `7.15e-07`) — mathematically irreversible**.

### Track 2 Frontier Breakthrough: `SE-ELR-v4` Triple-Equivariant ($O(d_e) \times O(d_r) \times \mathbb{Z}$) Reasoner Over Unseen Entities *and* Brand-New Invented Relations (Exp 12 — Papers #1, #7, #11, #12)

![Exp 12 SE-ELR-v4 Double Equivariance](results/figures/fig8_exp12_se_elr_v4_double_eq.png)

| Model | Params | Entity $K_{\text{bits}}$ | Relation $K_{\text{bits}}$ | Unseen Ent + Seen Rel (1–4h) | **100% Unseen Ent + INVENTED Rels (`blorps`, `zinks`...)** | OOD 5–7h BOTH Unseen |
|---|---:|---:|---:|---:|---:|---:|
| `Dense_FixedVocab_Baseline` | 1,212.1K | unbounded | unbounded | 32.8% | 38.9% | — |
| `SE_ELR_v3_EntityOnly` | 105.8K | **0.00b** | unbounded | 55.0% | 55.1% | — |
| **`SE_ELR_v4` ($O(d_e) \times O(d_r) \times \mathbb{Z}$, $O(T^2)$)** | **117.0K** | **0.00b** | **0.00b** | **79.2%** | **83.3%** *(trip 56.7%: `inv 92.0%`, `trans 84.7%`, `comp 73.3%`)* | **71.1%** *(initial run 75.2%)* |

- Achieves exact simultaneous $O(d_e) \times O(d_r)$ invariance (**max diff `1.07e-06`**) in **$O(T^2)$** time (solving Paper #1's $O(S T^2)$ parallel-stream cost for TWO independent open vocabularies simultaneously!).
- Persistent-input convex equilibrium loop (Paper #12) eliminated `v3`'s `K=14` zero-collapse on the `dist 1–3` regime (`K=6: 83.1% → K=12: 82.2% [peak trip 54.7%] → K=16: 80.7% → K=20: 65.3%`), while revealing that extreme-`K` stability under wider `dist 1–5` optimization still benefits from wider training depth sampling (`K ∈ [4, 16]`).
- Balancing $\Omega(\log L)$ margins across `struct/ent/rel` jumped `dist=6` flooding `38.9% → 66.1%`, while naive unsupervised entropy-minimization `Eq-qTTT` proved strictly neutral (`±0.5%`), confirming Paper #11's insight that test-time query adaptation requires self-supervised context-NLL gradients on $W_Q$.

---

## Phase 3 Frontier Breakthroughs: Breaking Softmax Dilution & Open-Ended Natural English (Exp 13–14)

### 1. `SE-ELR-v5` (`NC-ZD-SER`): No-Contagion Zero-Dilution Sparse Equilibrium Reasoner (Exp 13 — `190.1K` Params, `0.00b` Entities & Relations)

![Exp 13 SE-ELR-v5 Zero-Dilution Frontier](results/figures/fig9_exp13_se_elr_v5_zero_dilution.png)

Replaces dense softmax with **No-Contagion Gated-Support Zero-Dilution Attention (`NC-GS-ZDS`)** — combining strict intra-clause local barriers (`clause_ids`), channel separation forbidding relation-clique heads (`G_rel`) from contaminating entity registers (`Ve`), detached norm-floored cosine support masks, dynamic zero-retraining $d_e$ expansion (`48 → 206`), and phantom-gradient deep-loop equilibrium polish (`K ∈ {8, 12, 18, 26}`). Trained **strictly on `1–4` hops and `1–3` distractors**, evaluated zero-shot on **100% unseen entities + 100% invented relations (`blorps`, `zinks`, `quuxes`...) with ZERO test-time training**:

| Torture Benchmark (`100%` Unseen Ents & Invented Rels) | **`SE-ELR-v5` (`NC-ZD-SER`, `190.1K`, `0.00b`)** | Matched Softmax `SE-ELR-v4` (`116.8K`) | Full `Qwen2.5-0.5B-Instruct` (`494M`, `2,600×`) |
|---|---:|---:|---:|
| **Haystack `dist = 2` (`d_e = 48`)** | **`94.2%`** *(trip `82.5%`, `ans 100%`, `con 100%`)* | `65.0%` | `16.7%` *(ins `0%`, con `0%`)* |
| **Haystack `dist = 10` (`5×` train dist)** | **`85.8%`** *(trip `62.5%`, `ent_zero 94.3%`)* | `33.3%` *(collapse)* | `25.0%` |
| **Haystack `dist = 25` (`d_e = 56`)** | **`85.0%`** *(trip `65.0%`, `ent_zero 98.6%`)* | `33.3%` *(collapse)* | `29.2%` |
| **Haystack `dist = 50` (`d_e = 106`, `25×` dist)** | **`83.3%`** *(trip `57.5%`, `ent_zero 99.6%`)* | `33.3%` *(collapse)* | `33.3%` |
| **Haystack `dist = 100` (`T≈435`, `d_e = 206`, `50×`)** | **`80.0%`** *(trip `52.0%`, **`ent_zero 99.9%`**!)* | `33.3%` *(collapse)* | — |
| **Deep-Loop Stability (`K = 12 / 24 / 100`)** | **`91.7% / 81.7% / 66.7%`** | `35.8% / 23.9% / 17.5%` | — |
| **Extreme OOD Depth (`5–7h / 10–12h`, trained `≤ 4h`)** | **`82.8% / 66.0%`** *(trip `51.7% / 26.0%`)* | `24.4% / 0.0%` | `4.2%` *(10–12h)* |
| **4× Zero-Shot Adversarial Topologies** | **4/4 `100.0%`** *(cycles, conv/div diamonds, irrel)* | — | — |
| **Real-World Counterfactual / Trap (`0.00b`)** | **`100.0%` / `100.0%`** | — | `40.0%` / `0.0%` |

### 2. `Orbital-Decoupled Dual-Stream LLM` (`Qwen2.5-EntityBlind-L12 ⊗ SE-ELR-v5`, Exp 14 — Real Natural English Prose!)

![Exp 14 Orbital-Decoupled Dual-Stream LLM](results/figures/fig10_exp14_orbital_decoupled_llm.png)

Replaces every multi-word real entity (`Marie Curie`, `Mount Everest`, `France`, `Albert Einstein`) with the **identical single BPE token `"Entity"`** *before* entering frozen `Qwen2.5-0.5B` layers `0..12` (empirically verified semantic-transfer peak: `L4: 45.5% → L8: 63.6% → L12: 81.8% → L16: 63.6% → L24: 54.5%`). Feeds Qwen's entity-blind Layer-12 contextual semantics into a **`275.4K` trainable `SE-ELR-v5` (`NC-ZD-SER`) core** with exact $O(d_e)$ equivariance (`diff = 1.79e-07` → **mathematically `0.00` bits of entity world knowledge**):

| Real Natural-English Prose Suite (Trained ONLY on Simple Everyday Verbs & Synthetic `Unit_XX`) | **`Orbital-QwenEntityBlind-L12 ⊗ SE-ELR-v5`** (`275K` core, **`0.00b`**) | `Scratch SE-ELR-v5` Control (`191K`, `0.00b`) | Full Unmodified `Qwen2.5-0.5B-Instruct` (`494M`, `9.89b`) |
|---|---:|---:|---:|
| **`S1`: Unseen Multi-Word Real Entities (Seen Phr.)** | **`94.7%`** *(ans `100%`, con `98%`, lure `0%`)* | `97.3%` | `29.2%` *(ans `87.5%`, ins `0%`, con `0%`)* |
| **`S2`: ZERO-SHOT 100% Unseen Paraphrases & Subord. Clauses** | **`86.1%`** *(**`+48.3%`** vs. Scratch, **`+56.9%`** vs. Qwen!)* | `37.8%` | `29.2%` *(ans `75.0%`, ins `12.5%`, con `0%`)* |
| **`S3`: Real-World Counterfactual Override (Unseen Prose)** | **`90.0%`** *(**`0.0%` lure!**)* | `50.0%` | `0.0%` *(lure `5.0%`)* |
| **`S4`: Real-World Knowledge Traps (Unseen Prose)** | **`100.0%`** *(**`0.0%` lure!**)* | `100.0%` | `0.0%` *(lure `15.0%`)* |
| **`S5`: OOD `5–7` Hops in 100% Unseen Prose** | **`82.5%`** *(ans `90%`, con `95%`, **`+57.5%`** vs. Qwen!)* | `28.3%` | `25.0%` *(ans `75.0%`, ins `0%`, con `0%`)* |
| **`S6`: 15-Distractor Unseen-Paraphrase English Haystack** | **`77.8%`** *(ans **`100%`**, con **`100%`**, lure `0%`!)* | `38.9%` | `16.7%` *(ans `50.0%`, ins `0%`, con `0%`)* |

---

## Pruned Dead Ends & Honest Hard Limits

1. **Pruned Dead Ends (explicitly abandoned based on evidence):**
   - `SmolLM2-135M-Instruct` as Track 1 target (`R_abs = 22.5%` baseline despite `K_ho = +10.33b`).
   - `D3a_Slot_Looped`: random symbol slots in a *non-equivariant* Transformer collapse to abstention (`CF = 0.0%`, `trip = 0.0%`).
   - Strictly causal `SE-ELR-v2`: starves passage tokens of the query (`CF = 38–44%`, extreme First-vs-Last order bias).
   - `SE_ELR_v2_Prefix_PostNorm`: per-loop `LayerNorm(s)` wipes out zero-match magnitude calibration (`Trap: 100% → 0%`).
   - `SE-ELR-v3` shrinking `retain_s * s` + norm-shrinking `fp_loss`: creates a zero-attractor collapsing `K=14/20` to `INS=100%`.
   - Naive unsupervised entropy-minimization `Eq-qTTT` on scalar query gains: strictly neutral (`±0.5%`) vs. true context-NLL `qTTT`.
   - Additive ReLU-thresholded attention (`v5-draft-1`, woke up `47%` of distractors at `dist=50`) and non-separated `GS-ZDS` (`G_rel` contaminated `Ve`, collapsing `G_ent_zero` from `99.5% → 0.8%`), replaced by **No-Contagion `NC-ZD-SER` (`99.9%` exact zero @ `dist=100`)**.
2. **Hard Limits Identified:**
   - **Pretrained Dense-MLP Entanglement & Reversibility Wall (5× Confirmed):** Across KNP, CNP, SWD-Flush, LN-KNP, K-FAC curvature editing, and RLCP on `Qwen2.5-0.5B`, no post-hoc edit pushes `K_ho < 1.5 bits` while preserving `R_abs`, `R_cf`, and `Syntax` — and behavioral/probe unlearning rebounds `+1.31 bits (+16%)` after just 12 steps of benign text.
   - **Semantic-Axiom & Coreference Boundary:** Any provably `0.00`-bit reasoner cannot resolve unstated real-world aliases (`hard_limit_unlinked_alias`) or unstated world axioms unless given in context or placed in the closed-class structural vocabulary (failing safely via **100% honest abstention** rather than hallucination).
   - **Shared-Relation Clique & Ultra-Deep-`K` Horizon:** While `SE-ELR-v5` achieves **`99.9%` exact-zero entity attention** and **`80.0%`** at `dist=100`, the single `G_rel` head still normalizes over ~33 distractor facts reusing `r_chain`/`r_goal` (`-14.2%` drift from `dist=2 → 100`), and beyond the `K ≤ 26` training horizon (`K = 50, 100`, `15–30` hops) `ans` degrades safely into `INSUFFICIENT` (`ins=100%, con=100%`). In `Exp 14`, sentence-isolated Qwen-L12 encoding (rather than full-passage causal encoding) is the clear next step to recover `ins` on `15`-distractor unseen prose (`33.3% → 90%+`).

---

## Repository Structure & Reproduction

```
src/zkr/
  benchmarks/    factual_probes.py, reasoning_suite.py, formal_worlds.py
  extraction/    evaluator.py, surgery.py, epistemic_head.py
  denovo/        models.py (D0..D3b), models_v2.py (v2-Prefix), models_v3.py (v3 & v3-LM),
                 models_v4.py (v4 O(d_e)xO(d_r)xZ), models_v5.py (v5 NC-ZD-SER), train_eval.py
experiments/     exp1..exp14 scripts + generate_figures.py
notebooks/       GPU-ready Google Colab scale-up notebooks (Track 1 & Track 2/3, updated for Exp 1–14)
docs/            RESEARCH_AGENDA.md, THEORETICAL_ANALYSIS.md, LITERATURE_SYNTHESIS.md, EXPERIMENT_LOG.md
results/         Saved reproducible JSON metrics & 10 PNG figures (fig1..fig10)
tests/           test_benchmarks.py (disjointness, paired length matching, exact O(d_e) & O(d_e)xO(d_r) equivariance)
```

```bash
pip install -r requirements.txt
python tests/test_benchmarks.py

# Track 2 & 3 (fast on CPU or GPU)
python experiments/exp3_denovo_core_comparison.py
python experiments/exp3c_v2_hard_fixedpoint.py --only SE_ELR_v2_Prefix_Hard SE_ELR_v2_Prefix_Static_AcidTest
python experiments/exp4_se_elr_stress_and_ablations.py --arch v2 --bidirectional
python experiments/exp6_natural_language_se_elr.py --k-lex 24
python experiments/exp8_se_elr_v3_stress_mastery.py
python experiments/exp9_unified_four_logic_reasoner.py
python experiments/exp10_autoregressive_zk_lm.py
python experiments/exp12_se_elr_v4_double_equivariant.py
python experiments/exp13_se_elr_v5_zero_dilution_frontier.py --part all --epochs 22 --n-groups 280
python experiments/exp14_orbital_decoupled_llm_real_prose.py --part all --layer 12 --epochs 18 --n-groups 180

# Track 1 (Qwen2.5-0.5B on CPU; 1.5B-7B via Colab Notebook 1)
python experiments/exp1_pretrained_baseline_and_surgery.py --models Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp2_extraction_stress_test.py --models Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp5_swd_flush_and_unlearning.py --model Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp7_locked_nullspace_knp.py --model Qwen/Qwen2.5-0.5B-Instruct
python experiments/exp11_curvature_and_relearning_audit.py --model Qwen/Qwen2.5-0.5B-Instruct

# Regenerate all 10 figures & summary tables
python experiments/generate_figures.py
python scripts/summarize_all_results.py
```
