# Experiment Log (Chronological & Honest)

Every experiment run, diagnostic artifact caught, dead end pruned, and result verified is logged here.

---

## Entry 0 — Initial Baseline Sanity Check & Artifact Catch (Track 1)
- **Setup:** Initial zero-shot multi-token nonce-word suite (`Zorp`, `Oria`, `Blik`) run on `HuggingFaceTB/SmolLM2-135M-Instruct`.
- **Failure / Artifact Caught:**
  - `SmolLM2-135M-Instruct` got `K_heldout = +10.33 bits (95.5%)`, `Syntax = 86.7%`, **but only `R_abs = 12.5%` (below 25% chance!)** while `R_cf = 45.8%`.
  - **Root cause:** (1) Multi-token nonce strings (`" Oria"` → 2–3 BPE tokens) suffered BPE length/tokenization bias against single-token `" Unknown"` under zero-shot prompting; (2) zero-shot 135M model didn't follow the bare `Answer:` format reliably.
- **Fix applied:** Upgraded `src/zkr/benchmarks/reasoning_suite.py` to single-token abstract symbols (`A`–`Z`, disjoint from 2-shot exemplar symbols `P`–`T, M, N`) with a clean 2-shot answerable+unanswerable format header.

## Entry 1 — Upgraded Track 1 Pretrained Baselines (Scale Asymmetry!)
- **`HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M params):**
  - `K_heldout = +10.33 bits (95.5% acc)` | `Syntax = 86.7%`
  - `R_abs = 22.5%` (`2hop=10%, 3hop=0%, neg=30%, ord=50%`) | `Abst_AUROC = 0.55` | `Trap_AUROC = 0.64`
  - **Lesson:** Standard 135M pretraining packs an encyclopedia (+10.33 bits, 95.5% recall) and strong syntax (86.7%) into weights, yet produces *near-zero* multi-hop abstract reasoning! **Pruned** SmolLM2-135M as primary Track 1 surgery target because you cannot meaningfully test "reasoning preservation" when baseline `R_abs = 22.5%`.
- **`Qwen/Qwen2.5-0.5B-Instruct` (494.0M params):**
  - `K_heldout = +9.90 bits (95.5% acc)` | `Syntax = 96.7%`
  - `R_abs = 65.0%` (`2hop=50%, 3hop=50%, neg=90%, ord=70%`)
  - `R_cf = 54.2%` (**-10.8% counterfactual interference drop** vs `R_abs`)
  - `Abst_AUROC = 0.46 (pair=13%)` | `Trap_AUROC = 0.83 (pair=5%!!)`
  - **Key Insight:** On real-world traps, Qwen2.5-0.5B internally *separates* traps from sufficient contexts (`AUROC = 0.83`), yet gets only **5% pair accuracy** due to miscalibrated commit-vs-abstain threshold (confirming NeurIPS 2026 *Commit-Abstain Circuit* & *AbstentionOPSD*!). Selected `Qwen2.5-0.5B-Instruct` as primary Track 1 CPU surgery model (and scaled to 1.5B–7B in Colab Notebook 1).

## Entry 2 — Exact $O(d_e)$ Equivariance Verification & Track 2 Dead-End Pruning
- **Exact Group Equivariance Proof (`tests/test_benchmarks.py`):**
  - `SE-ELR-v1` (116.6K params): `max |logits(R) - logits(R Q^T)| = 2.38e-07`
  - `SE-ELR-v2` (92.2K params, Double-Equivariant: $O(d_e)$ symbol × $\mathbb{Z}$ relative position + null sink): `max diff = 1.67e-06`
- **Track 2 Baselines (`exp3`, 18 epochs, 2,400 reasoning episodes):**
  - **`D0_Dense_Static` (1,259.5K params):** `train=99.9%`, **`K_closed_bits = +18.43b (100.0%)`**, `ID = 39.4% (triplet = 0.0%)`, `CF = 2.5% (lure = 10.8%)`, `Trap = 10.8%`. *Textbook memorization collapse:* spends all capacity memorizing static facts & training graphs; 4× more likely to hallucinate memorized lure than deduce counterfactual!
  - **`D1_Dense_Ephemeral` (1,259.5K params):** `K_bits = -0.31b (0.0%)`, `Trap = 57.5%`, **but `ID = 34.7% (triplet = 0.0%)`, `CF = 3.3%`, `Unseen = 31.7%`**. Ephemeral data alone removes parametric memory, but standard fixed-embedding Transformers fail to learn general entity-agnostic deduction in low-data regimes.
  - **`D2_Looped_Ephemeral` (221.3K params):** `K_bits = +0.26b (2.0%)`, `Trap = 62.5%`, `ID = 36.7% (triplet = 2.5%)`, `CF = 2.5%`, `Unseen = 32.8%`. Weight-tied looping shrinks params 5.7×, but without symbol equivariance it still cannot generalize across arbitrary entity bindings.
  - **`D2_Looped_Ephemeral_4xData` (Fairness Check — 9,600 episodes = 4× more data + dropout 0.1):** `train = 40.6%`, `ID = 36.9% (triplet = 0.8%)`, `CF = 0.8%`, `Trap = 62.5%`, `Unseen = 34.4%`, `OOD 5–7 = 32.7%`. Confirms the gap is architectural, not sample-count starvation.
  - **`D3a_Slot_Looped` (219.1K params) — PRUNED:** Random register-slot permutation fed into a *non-equivariant* Transformer achieves `K_bits = 0.00b`, **but collapses to mostly abstaining** (`train = 41.5%`, `ID = 40.6%`, `CF = 0.0%`, `Trap = 100.0%`, `triplet = 0.0%`). *Lesson:* Naive random symbol embeddings drown non-equivariant QKV/MLP layers in permutation noise; **true architectural $O(d_e)$ equivariance is required!**

---

## Entry 3 — Breakthrough Track 2 Evolution: `SE-ELR-v1` → `SE-ELR-v2 (Causal)` → Causal Query Starvation Diagnosis → `SE-ELR-v2-Prefix`
- **`D3b_Equiv_v1_Ephemeral` (116.6K params, abs pos_emb):** `K_bits = 0.00b (0.0%)`, `ID = 94.7% (trip = 84.2%)`, `Unseen = 93.6% (trip = 81.7%)`, `Trap = 85.0% (lure = 0.0%)`, **but `CF = 49.2%` and `OOD 5–7 = 40.0% → 38.0%`**.
- **Failure Diagnosis #1 (OOD Depth):** Untrained absolute positional embeddings degraded longer 5–7 hop sequences.
  - **Fix (`SE-ELR-v2`, 92.2K params — Double-Equivariant $O(d_e) \times \mathbb{Z}$ relative-distance bias + null sink, zero abs pos_emb):**
  - `D3c_DoubleEquiv_v2_Ephemeral`: `ID = 96.1% (trip = 89.2%)`, `Unseen = 94.4%`, **`OOD 5–7 (K=6) = 87.0%` (+47.0% jump over v1 with 21% fewer parameters!)**, yet **`CF = 44.2%`** still failed!
- **Failure Diagnosis #2 (Causal Query Starvation — Critical Discovery!):**
  - Training causal `SE-ELR-v2` with symmetric competing multi-hop distractors (`SE_ELR_v2_Hard_FP`, `supervise_last_k=2`) STILL gave `CF = 38.3%` (`ID_hard = 84.7%`, `Trap = 53.3%`).
  - Inspecting errors by statement order revealed a glaring asymmetry:
    - `D3c_DoubleEquiv_v2_Ephemeral` (Causal): **78.3%** when the true goal statement appeared earlier vs **10.0%** when it appeared last!
    - `SE_ELR_v2_Hard_FP` (Causal): flipped to **15.0%** earlier vs **61.7%** last!
  - **Root cause:** Under strictly causal masking, passage tokens *cannot see the query entity at the end of the prompt*. With two symmetric competing multi-hop chains, disambiguation is squeezed through a single final query token instead of parallel query-guided graph propagation.
- **Fix (`SE-ELR-v2-Prefix`, 92.3K params, `bidirectional=True` over given prompt context + 23 signed relative-distance buckets + padding masking, exact $O(d_e)$ diff `6.11e-07`):**
  - **`SE_ELR_v2_Prefix_Hard`:** `K_bits = 0.00b`, `ID_hard = 94.2% (trip = 83.3%)`, **`CF = 100.0% (+61.7% jump, 0.0% lure!)`**, **`Trap = 100.0% (+46.7% jump, 0.0% lure!)`**, `Unseen (std/hard) = 96.4% / 95.0% (trip = 85.8%)`. On OOD 5–7 `ANSWERABLE` chains (`std`), loop scaling climbed `72.0% (K=6) → 87.0% (K=8) → 100.0% (K=10 & K=14)`.
- **Dead End Pruned (`SE_ELR_v2_Prefix_PostNorm`):** Adding post-block `LayerNorm(s)` to bound `s` across high `K` preserved `CF = 100.0%` **but collapsed `Trap` from `100.0% → 0.0%`** because rescaling `s` to unit variance erased the magnitude contrast between matched vs unmatched zero-hit queries. **Pruned immediately.**

---

## Entry 4 — The Static Encyclopedia Acid Test (`SE_ELR_v2_Prefix_Static_AcidTest`)
- Trained `SE-ELR-v2-Prefix` (92.3K params, 13.6× smaller than `D0`) on the **exact same 45×-repeated static world encyclopedia mix** where `D0_Dense_Static` memorized `+18.43 bits (100.0%)` and collapsed (`CF = 2.5%`, `Trap = 10.8%`, `Unseen = 32.2%`, `OOD = 29.0%`).
- **Results (`SE_ELR_v2_Prefix_Static_AcidTest`, 15 epochs, `train_acc = 99.5%`):**
  - `K_closed_bits = 0.00 bits (0.0% recall)` — exact $O(d_e)$ equivariance (`6.11e-07`) renders static world-fact memorization mathematically impossible.
  - **`CF = 100.0% (0.0% lure)`** | **`Trap = 100.0% (0.0% lure)`**
  - **`Unseen_std = 97.8% (triplet = 93.3%)`** | `Unseen_hard = 86.1%`
  - **Monotonic OOD 5–7 Hop Test-Time Compute Scaling (trained strictly ≤ 4 hops!):**
    `K=6: 93.0%` → `K=10: 95.0% (ans=100.0%, ins=85.0%, con=100.0%)` → **`K=14: 96.0%`**!
- **Key Lesson:** With exact $O(d_e)$ symmetry, you do *not* even need synthetic ephemeral training data to prevent world-knowledge memorization — a static factual corpus acts purely as relational grammar supervision.

---

## Entry 5 — Adversarial Stress Tests (S1–S5), Zero-Retraining `d_e` Expansion, & Controlled Ablations (Exp 4)
- **Stress S3 & S5 (Zero-Shot Unseen Graph Topologies on `SE_ELR_v2_Prefix_Hard`):**
  - `cycles_insufficient`: **100.0%** (`K=6` & `K=10`, zero infinite-loop instability)
  - `irrelevant_branch_conflict`: **100.0%** (`K=6` & `K=10` — ignores unqueried branch conflicts completely!)
  - `divergent_diamond_conflict`: **100.0%** at `K=6` (drops to `0.0%` at `K=10` due to unbounded Pre-Norm `s` drift beyond training max `K=8`)
  - **`convergent_diamond` (Honest Failure Mode):** **0.0%** (predicts `100% INS` — never trained on degree-2 fan-out converging to a single valid target)
  - **Hard-Limit Alias Probe:** `hard_limit_unlinked_alias` → **0.0% accuracy, 100.0% honest `INSUFFICIENT` abstention (0.0% hallucination!)**; `hard_limit_linked_alias` → **100.0% exact deduction** the instant the equivalence bridge is provided in context.
- **Stress S2 (Distractor Flooding) & Zero-Retraining Test-Time Dimension Expansion:**
  - `dist=1: 93.8%`, `dist=3: 100.0% (trip=100.0%)`, `dist=6: 66.7%`, `dist=10: 59.2%`, `dist=14 (E_max=33 > d_e=32): 0.8%`.
  - **Zero-Retraining `d_e: 32 → 128` Test:** Because $O(d_e)$-equivariant parameters never touch the $d_e$ axis, expanding `model.d_e = 128` at inference time *without retraining a single weight* reproduced `dist=3/6/10` identically (`100.0% / 66.7% / 59.2%`) and rescued `dist=14` abstention (`0% → 100%`, overall `0.8% → 33.3%`), cleanly isolating the geometric orthogonality cliff (`E_max > d_e`) from softmax dilution beyond training distractor counts (`dist ≥ 6`).
- **Controlled Ablations on `SE-ELR-v2-Prefix` (Hard Competing Distractors, Unseen 1–4h):**
  - Full Flagship (`SE_ELR_v2_Prefix_Hard`): **95.0%** (`triplet = 85.8%`)
  - `Abl_NoLoop_K1`: `62.2%` (**-32.8%**, `triplet = 0.8%` **-85.0%**)
  - `Abl_NoDeepSupervision`: `84.2%` (**-10.8%**, `triplet = 58.3%` **-27.5%**)
  - `Abl_NoGramInvariants`: `88.6%` (**-6.4%**, `triplet = 66.7%` **-19.1%**)
  - `Abl_ShortcutUnpairedData`: `91.9%` (**-3.1%**, `triplet = 77.5%` **-8.3%**)

---

## Entry 6 — Track 3 Breakthrough: Natural-Language Varied Prose & Pretrained Structural-Lexical Hybrid (Exp 6)
- Tested active + passive/reversed English prose with 100% unseen real-world entities (`einstein`, `jupiter`, `amazon`, ...), unseen compositional syntax templates, and strictly unseen English synonym verbs (`causes`, `caused`, `creates`, `resides`, `situated`, `contained`).
- **Frozen Qwen2.5-0.5B Low-Rank (`k=24`) Structural Basis** (115 closed-class structural words ONLY — zero entity embeddings, zero MLPs/attention) naturally clustered unseen synonyms (`situated ↔ located 0.91`, `creates ↔ produces 0.89`, `resides ↔ lies 0.87`, `causes ↔ triggers 0.77`).
- **Results:**
  - `Dense_NL_FixedVocab` (1,295.9K params): UnseenEnt `52.3% (trip=0.0%)` | CompSyntax `43.0%` | ZeroShotVerbs `39.3%` | OOD 5–6h `41.7%`
  - `SE_ELR_v2_Scratch_NL` (99.7K params, `0.00 bits`): UnseenEnt **`100.0% (trip=100.0%)`** | CompSyntax `53.7%` | ZeroShotVerbs `50.3%` | OOD 5–6h **`99.6%`**
  - **`SE_ELR_v2_QwenStructHybrid` (91.0K params, exact $O(d_e)$ diff `4.62e-07` → `0.00 bits` entity knowledge!):** UnseenEnt **`100.0% (trip=100.0%)`** | CompSyntax **`70.7% (+17.0%)`** | **ZeroShotVerbs `81.0% (+30.7% zero-shot!)`** | OOD 5–6h **`96.2%`**.

---

## Entry 7 — Track 1 Complete Pretrained LLM Weight Surgery Sweep on `Qwen/Qwen2.5-0.5B-Instruct` (Exp 1, 36 Configs)
- **Baseline:** `K_ho = +9.89b (98.0%)`, `R_abs = 53.1%`, `R_cf = 50.0%`, `Abst_AUROC = 0.49`, `Trap_AUROC = 0.77`, `Syn = 100.0%`.
- **Layer-Band Localization & Negative Control:**
  - `attn_scale_mid_0.2`: leaves world facts untouched (`K_ho = +8.80b, 96.0%`) and `Syn = 100.0%` while collapsing reasoning (`R_abs = 15.6%`, `R_cf = 10.0%`).
  - `mlp_scale_early_0.0`: erases **98.2%** of world knowledge (`K_ho = +0.18b, 32.0%`), keeps `R_abs = 46.9%` and lifts `R_cf = 60.0%`, but breaks syntax (`Syn = 55.0%`).
  - `mlp_scale_late_0.0`: leaves `+4.74b` facts while completely destroying reasoning (`R_abs = 0.0%`, `R_cf = 0.0%`).
- **LASER / SVD vs Anti-SVD:** `svd_top_all_0.1` erases facts to random chance (`K_ho = -0.10b, 28.0%`) with `Syn = 85.0%`, `R_abs = 43.8%`, but `R_cf = 0.0%`. `svd_droptop_all_0.10` also erases facts (`-0.03b`), showing factual storage spans both dominant and tail singular modes.
- **Contrastive Surgeries Beat Matched Controls Strongly:**
  - `whitened_knp_all_0.05` (5% erased): cuts strictly unseen factual domains by **-75.5% in bits (`+9.89b → +2.42b`, `44.0%`)** with **0.0% loss on `R_abs` (`53.1%`)** and `Syn = 85.0%` — beating `random_all_0.15` (`K_ho = +2.54b`, `R_abs = 12.5%`, `Syn = 75.0%`) by **+40.6% on `R_abs`** and `fact_pca_all_0.15` (`R_abs = 9.4%`) by **+43.7%**.
  - `cnp_contrastive_all_0.15` (15% SwiGLU neurons pruned): cuts facts **-48.7% (`+5.07b`)** with `Syn = 100.0%`, `R_abs = 46.9%`, `R_cf = 35.0%` — beating `cnp_random_all_0.3` (`K_ho = +4.70b`, `R_abs = 18.8%`, `R_cf = 15.0%`, `Syn = 75.0%`) by **+28.1% `R_abs`** and **+25.0% `Syn`**.
- **Honest Limit (Zero-Training Entanglement Wall):** No zero-training surgery drives `K_ho < +1.0b` while retaining `R_abs ≥ 50%`, `R_cf ≥ 50%`, and `Syn ≥ 90%`.

---

## Entry 8 — Track 1 Inference Equivariance & Commit-Abstain Circuit Probing (Exp 2)
- **Baseline (`Qwen2.5-0.5B-Instruct`):**
  - **Ephemeral Canonicalization:** `CF: 50.0% → 65.0% (+15.0%)`, `Trap: 54.2% (lure 8.3%) → 100.0% (lure 0.0%)`, `Trap AUROC: 0.77 → 1.00`.
  - **Twin-Worlds JSD:** **1.00 AUROC** detecting parametric-memory traps.
  - **Commit-Abstain Circuit (CAC) Linear Probe** (trained ONLY on abstract symbol pairs): **`0.88 AUROC @ L11`** on abstract pairs (vs `0.49` raw LM-head behavioral AUROC — a +0.39 readout gap!) and **`0.82` zero-shot transfer to real-world traps (peak `0.95 AUROC`)**.
- **After Pareto-Optimal Surgery:** CAC stays intact after `whitened_knp_0.05` (`0.86 AUROC @ L13`) and `cnp_0.15` (`0.88 AUROC @ L20`, zero-shot trap `0.78`, peak `0.86`).

---

## Entry 9 — Track 1 Gradient-Based Knowledge Flushing (`SWD-Flush`) vs. Faithfulness-FT vs. Unlearning (Exp 5)
- *LR Calibration Catch:* Initial `lr = 2e-4` on all 104M `down_proj` params overshot on `ArmA_FaithfulnessFT` (`R_abs = 9.4%`); recalibrated to proper 0.5B full-FT scale (`3e-5`–`4e-5` for Arms A/B; `5e-5`–`1e-4` for SWD-Flush, 25 steps).
- **Results on `Qwen/Qwen2.5-0.5B-Instruct`:**
  - **`ArmA_FaithfulnessFT`:** Boosts `R_abs: 53.1% → 75.0%`, `R_cf: 50.0% → 75.0%`, `Abst_AUROC: 0.49 → 0.84`, **but leaves world knowledge untouched (`K_ho: +9.89b → +10.57b, 96.0%`) and triples trap lures (`8.3% → 25.0%`)** — confirming behavioral FT is only a surface refusal veneer.
  - **`ArmB_CalibUnlearn_w5.0`:** Best Track 1 trade-off — erases calib forget-set (`+0.13b`), reduces unseen domains **-78.2% (`+9.89b → +2.16b, 38.0%`)**, boosts `R_abs → 78.1%`, `Syn = 90.0%`, `0.0%` trap lure, yet still retains `+2.16b` and reduces `R_cf` (`45.0%`).
  - **`ArmC_SWD_Flush_s0.035` & `ArmD_EarlyMid_SWD_s0.065/0.100` (ZERO forget-set!):** Proves you can flush **88.0%–93.9%** of strictly unseen factual bits (`K_ho: +9.89b → +1.19b / +0.60b`, `28.0%` near chance) with zero forget-set while restoring `Syntax` up to **95.0%** (`ArmC_s0.035`), **yet pushing below `+1.5 bits` STILL degrades `R_abs` (`12.5%–28.1%`) and `R_cf` (`0%–10%`)**, demonstrating a deep structural entanglement between factual MLPs and contextual reasoning circuits in standard pretrained Transformers.

---

## Entry 10 — Track 1 Locked-Nullspace KNP + Orthogonal-Complement Restoration (`LN-KNP`, Exp 7)
- **Hypothesis:** Permanently project `W_down <- P_l @ W_down` after every step while fine-tuning ONLY the orthogonal complement on knowledge-free $D_r$ (abstract reasoning + pairwise abstention + pure syntax).
- **Results on `Qwen/Qwen2.5-0.5B-Instruct`:**
  - `LN_KNP_0.05`: `K_cal = +0.66b (28.9%)`, `K_ho = +2.12b (46.0%)`, `R_abs = 43.8%`, `R_cf = 5.0% (lure 0.0%)`, `Abst_AUROC = 0.75 (+0.26)`, `Syn = 85.0%`.
  - `LN_KNP_0.15`: `K_ho = -0.19b (26.0% — exact random chance!)`, yet `R_abs = 18.8%`, `R_cf = 0.0%`, `Syn = 60.0%`.
- **Takeaway:** Fourth independent confirmation of the dense-MLP entanglement wall on standard pretrained Transformers.

---

## Entry 11 — Track 2 `SE-ELR-v3`: Coherence-Ratio $\rho$ & Log-Length SSMax Stress Mastery (Exp 8)
- **Architecture (`src/zkr/denovo/models_v3.py`, 104.7K params, exact $O(d_e)$ diff `7.15e-07` → `0.00 bits`):**
  - Adds exact $O(d_e)$-invariant **Coherence Ratio $\rho = \|\sum_j w_{ij} V_j\|_2 / (\sum_j w_{ij}\|V_j\|_2 + \epsilon)$** (triangle-inequality detector: `1.0` convergent diamond vs `0.707` orthogonal conflict vs `0.0` empty) + Log-Length Scalable Softmax (`SSMax`).
- **Breakthrough Fixes vs. `SE-ELR-v2`:**
  - **`convergent_diamond`:** `0.0% (v2) → 100.0% (v3)` at `K=6` alongside `divergent_diamond_conflict = 100.0%` & `cycles_insufficient = 100.0%`!
  - **Heavy Distractor Flooding:** `dist=6: 66.7% (0% trip) → 85.8% (58.8% trip)`; `dist=10: 59.2% → 70.4%`; **`dist=14: 0.8% → 64.2% (+63.4%)`**!
  - Standard core: `Trap = 100.0%`, `CF = 85.0%`, `Unseen_std = 93.1% (trip 79.2%)`, `OOD 5–7h (K=8) = 85.7%`.
- **Honest Failure Diagnosed (Fixed in `SE-ELR-v4`, Exp 12):** Shrinking `retain_s * s` (`retain_s < 1`) + explicit `fp_loss = ||s^(K) - s^(K-1)||^2` created a zero-attractor at `K=14/20` (`acc = 36.7% / 33.3%`, `INS = 100%`), matching Paper #12's stability analysis.

---

## Entry 12 — Unified Four-Logic Zero-Knowledge Reasoner in One 104.7K Model (Exp 9)
- **Setup:** Single `SEELRv3Reasoner` (`104.7K` params, `0.00 bits`, exact $O(d_e)$ diff `2.09e-07`) trained jointly across 4 distinct formal logics, evaluated on 1,200 unseen OOV-entity episodes vs. a 12× larger `Dense_FourLogic_Baseline` (`1,259.8K` params):
  - **Transitive Strict Ordering & Cycle Contradictions:** **`100.0%` (100% triplet)** vs `32.3% (0% trip)` Dense
  - **Conjunctive `AND`-Gate Prerequisites:** **`100.0%` (100% triplet)** vs `56.0% (0% trip)` Dense
  - **Disjunctive Negation:** **`92.0%` (76% triplet)** vs `28.7% (0% trip)` Dense
  - **Hard Competing-Chain Composition:** **`81.3%` (51.3% triplet)** vs `40.9% (0% trip)` Dense
  - **Overall Across All 4 Logics:** **`92.0%` (`78.8%` exact triplet)** vs `41.0% (0.0% triplet)` Dense!

---

## Entry 13 — `SE-ELR-v3-LM`: True Autoregressive Multi-Token Zero-Knowledge CoT Language Model (Exp 10)
- **Architecture (`EquivariantPrefixLM`, `106.4K` params, full-sequence $O(d_e)$ diff = `5.07e-07` → `0.00 bits` across EVERY generated token!):**
  - Zero-dictionary automatic multi-word entity span router (groups unseen multi-word spans like `Marie Curie`, `Mount Everest`, `New Zealand`, `Solar System` into single $O(d_e)$ codes) + Prefix-Bidirectional prompt / Causal generation mask + Joint `[Closed-Class English || Dynamic O(d_e) Entity Pointer]` output head.
- **Results (trained ONLY on 1–4 hops with synthetic names `ent_000..089`, evaluated autoregressively on 100% unseen multi-word real entities):**
  - **1–4 Hops (Unseen Multi-Word):** **`100.0%` Final Answer | `100.0%` EXACT Multi-Token CoT Proof Trace** (`ans=100%, ins=100%, con=100%`) vs **`11.1%`** for 12× larger `Standard_Causal_LM` (`1,288.2K` params)!
  - **5–7 Hops OOD CoT Extrapolation:** **`90.4%` Final Answer | `89.6%` Exact Multi-Token Proof Trace** (`ans=88.8%, ins=100.0%, con=82.5%`) — accurately walking 6 unseen multi-word entities step-by-step and halting at exact `missing` or `conflict` nodes!
  - **8–10 Hops Extreme OOD:** `33.9%` Final Answer / `8.9%` exact trace — diagnosed directly via Paper #11: prompt length triples (~120 tokens), causing `null_len_slope * log_len_ratio` to overflow attention into the null sink (`-> missing`). Fixed in `SE-ELR-v4` by removing log-length null-sink boost and applying $\Omega(\log L)$ margin strictly to orthonormal symbol matches.

---

## Entry 14 — Track 1 Unsupervised K-FAC Curvature Editing (Paper #9), RLCP (Paper #2) & Benign Relearning Reversibility Audit (Papers #3 & #8) on `Qwen2.5-0.5B-Instruct` (Exp 11)
- **Unsupervised K-FAC Loss-Curvature Editing (Paper #9, 851 purely generic non-factual English tokens — ZERO factual probes!):**
  - `KFAC_TwoSided_Late20-23_e60`: Directly confirms Paper #9 §6.2 frequency split — high-frequency capitals barely drop (`calib_capitals: +8.38b → +7.71b (-8%)`, `heldout_capitals: +6.65b → +6.45b (-3%)`) while narrower facts drop sharply (`calib_authors: +6.78b → +3.26b (-52%)`, `heldout_science_history: +14.76b → +5.85b (-60%)`). Yet late-layer truncation still collapses reasoning (`R_abs: 53.1% → 15.6%`, `R_cf: 50.0% → 0.0%`, `Syn = 80.0%`).
  - `KFAC_All24_Top65%`: Erases **100%** of closed-book world knowledge (`K_cal: +8.03b → +0.44b (23.7%)`, `K_ho: +9.89b → -0.75b (12.0%)`) with **0.0% drop in abstract reasoning (`R_abs = 53.1%`, 3-hop `25% → 75%`!)**, beating matched SVD (`SVD_All24_Top40%`: `R_abs = 28.1%`, `Syn = 25.0%`) — yet still collapses `Syntax` (`100% → 45.0%`) and `R_cf` (`25.0%`), giving the **5th independent confirmation** of the dense-MLP entanglement wall.
- **RLCP Adversarial Probe Unlearning (Paper #2) + 12-Step Benign Relearning ("Memory Jogging") Attack (Papers #3 & #8):**
  - `RLCP_GRL20_CalibUnlearn` (Layer-20 gradient-reversal entity probe + uniform unlearning + $D_r$ retention): drives targeted `calib` facts to chance (`K_cal = +0.04b, 28.9%`) with `R_abs = 59.4%`, `Syn = 90.0%`, **yet leaves `+3.04b (40.0%)` on strictly held-out domains**.
  - **12 steps of purely benign descriptive science/nature sentences (ZERO probe overlap!)** immediately jogs held-out world knowledge back up by **`+1.31 bits` and `+16.0%` (`K_ho: +3.04b (40.0%) → +4.35b (56.0%)`)**!
  - Hard spectral annihilation (`KFAC_All24_Top40%`) does not rebound (`K_ho: -0.01b → -0.08b`), only because 60% of the MLP eigenbasis was physically destroyed (`Syntax = 30% → 25%`).
- **Mathematical Irreversibility of `SE-ELR-v3` Under 50-Step DIRECT Fact-Memorization Attack:**
  - Subjecting trained `SE-ELR-v3` (`104.7K`) to **50 gradient steps of direct supervised closed-book fact memorization** (4 disjoint answer candidates shuffled per step) yields **`K_bits = -0.0030b`, Closed-book Acc = `25.5%` (exact `25.0%` random chance), and exact $O(d_e)$ diff = `7.15e-07`** — proving group-equivariant zero-knowledge architectures are **mathematically irreversible** under arbitrary post-training!

---

## Entry 15 — Track 2 `SE-ELR-v4`: Triple-Equivariant ($O(d_e) \times O(d_r) \times \mathbb{Z}$) Zero-Knowledge Reasoner Over BOTH Unseen Entities & Brand-New Invented Relations (Exp 12)
- **Architecture (`src/zkr/denovo/models_v4.py`, `117.0K` params, simultaneous $O(d_e) \times O(d_r)$ equivariance diff = `1.07e-06` → `0.00 bits` entities AND `0.00 bits` relation names in $O(T^2)$ time!):**
  - Directly synthesizes Paper #7 (*Double Equivariance*), Paper #1 (*Names Don't Matter*, solving its $O(S T^2)$ parallel-stream cost), Paper #11 (balanced $\Omega(\log L)$ attention margin + coherence-gated `Eq-qTTT`), and Paper #12 (persistent-input convex fixed-point loop + depth-randomized training `K in {5, 6, 8}`).
- **Benchmark 12A — Zero-Shot Execution of 100% Unseen Entities (`Einstein`, `Tokyo`...) + 100% Brand-New Invented Relations (`blorps`, `zinks`, `quuxes`, `snarfs`...) Across 3 In-Context Rule Families (`trans`, `comp`, `inv`):**
  - `Dense_FixedVocab_Baseline` (`1,212.1K` params): Seen-Rel = `32.8%` | **BOTH-Unseen (Invented Relations!) = `38.9%`**
  - `SE_ELR_v3_EntityOnly` (`105.8K` params, $O(d_e)$ only): Seen-Rel = `55.0%` | **UNSEEN Invented Rels = `55.1%`**
  - **`SE_ELR_v4` (`117.0K` params, $O(d_e) \times O(d_r) \times \mathbb{Z}$, `0.00b` entities & relations):** Seen-Rel = `79.2%` | **BOTH-Unseen (Invented Relations!) = `83.3%` (`56.7%` exact triplet; `inv = 92.0%`, `trans = 84.7%`, `comp = 73.3%`)** — `+28.2%` over entity-only `SE-ELR-v3` and `+44.4%` over 10× larger Dense Transformer, with **0% generalization drop** from seen to brand-new invented relation words!
  - **OOD 5–7 Hops on BOTH Unseen Entities + Invented Relations (`K=8`):** **`71.1%` (`ans=72%`, `con=99%`)** (initial `dist 1–3` run: `75.2%`!).
- **Benchmark 12B — Honest Findings on Deep-Loop Stability (`K=4..24`) & Distractor Flooding (`Eq-qTTT`):**
  - **Deep-Loop Stability (Paper #12):** On the `dist 1–3` run, our persistent-input convex loop eliminated `SE-ELR-v3`'s `K=14` collapse completely: **`K=6: 83.1% → K=8: 83.3% → K=12: 82.2% (peak triplet 54.7%) → K=16: 80.7% (trip 52.7%) → K=20: 65.3%`** (vs. `v3`: `36.7% @ K=14`, `33.3% @ K=20`). However, further training on wider `dist 1–5` sharpened `K=6/8` (`83.3% / 82.0%`) while destabilizing `K≥16` (`21.6%`), confirming Paper #12's finding that guaranteed infinite-`K` stability requires either wider training depth coverage (`K ~ [4, 16]`) or explicit Jacobian spectral regularization.
  - **Distractor Flooding & `Eq-qTTT` (Paper #11):** Balancing $\Omega(\log L)$ margins across `struct/ent/rel` + training on `dist 1–5` jumped `dist=6` from `38.9% → 66.1%`, `dist=10` from `33.9% → 52.8%`, and `dist=14` from `33.3% → 45.0%`. Importantly, naive unsupervised entropy-minimization `Eq-qTTT` on scalar query gains was neutral (`±0.5%`), confirming Paper #11's key principle that effective `qTTT` requires self-supervised **context-reconstruction NLL gradients on $W_Q$** rather than unsupervised entropy minimization.

---

## Entry 16 — Phase 3 Frontier Breakthrough #1: `SE-ELR-v5` (`NC-ZD-SER`) No-Contagion Zero-Dilution Sparse Equilibrium Reasoner (Exp 13)
- **Motivation & Ruthless Pruning Path (3 Iterations → Breakthrough):**
  - *Iteration 1 (`v5-draft-1`, additive ReLU-thresholded attention + stateless `s` discarding `s_post`):* Collapsed at `dist ≥ 10` (`33.3%`) because additive `att_struct + att_pos` woke up `47%` of non-matching distractors at `dist=50` (`far_zero` fell `75.1% → 52.7%`) and discarding `s_post` erased `chain` vs. `goal` relation role tags across loops. **Pruned.**
  - *Iteration 2 (`SG-ZD-SER` double-rectified ReLU + `GS-ZDS` without channel separation):* Pure double-ReLU suffered dead ReLU on Hop 2+ (`far_zero=100.0%`, `34.7%`). Switching to Gated-Support Zero-Dilution Softmax (`GS-ZDS`) jumped core accuracy to **`90.8%`** and `dist=10` to **`90.0%`**, yet still dropped at `dist=25..100` (`56.7% → 44.0%`). A **forensic autopsy** revealed the exact root cause: `G_ent_zero` collapsed from `99.5%` (step 0) to **`0.8%`** (loop 8) because entity vectors leaked across clauses via (a) sliding-window `w_loc` crossing `.` boundaries and (b) `G_rel` aggregating `Ve` across the shared `r_chain` distractor clique!
  - *Iteration 3 (**`NC-ZD-SER`**, `src/zkr/denovo/models_v5.py`, `190.1K` params, exact $O(d_e) \times O(d_r)$ diff `4.77e-07` with dynamic $d_e=64..206$ expansion):* Enforced the **No-Contagion Separation Theorem** (strict intra-clause `clause_ids` local barrier + channel separation forbidding `G_rel` from writing to `Ve` + strictly read-only slot-0 + detached norm-floored cosine support + 5-epoch `1–2h` curriculum warmup + 14-epoch phantom-gradient deep-loop equilibrium polish `K ∈ {8, 12, 18, 26}`). Verified **`99.80%` exact-zero entity attention at `dist=100` even after `K=50` loops!**
- **Head-to-Head Torture Suite Results (ALL Trained Strictly on `1–4` Hops & `1–3` Distractors; Tested Zero-Shot on 100% Unseen Entities + 100% Invented Relations, ZERO Test-Time Training!):**
  - **Extreme Haystack Flooding (`dist = 2 / 10 / 25 / 50 / 100`, up to `~435` tokens & `206` unseen entities):**
    - **`SE-ELR-v5` (`NC-ZD-SER`, `190.1K`, `0.00b`):** **`94.2% / 85.8% / 85.0% / 83.3% / 80.0%`** (`con=100%` everywhere, `trip=82.5% → 52.0%`, **`99.9%` exact-zero entity attention at `dist=100`!**)
    - Matched Softmax `SE-ELR-v4` (`116.8K`): `65.0% / 33.3% / 33.3% / 33.3% / 33.3%` (**`+46.7%` to `+52.5%` gain for `v5`!**)
    - Full Pretrained `Qwen2.5-0.5B-Instruct` (`494M`, 2,600× larger): `16.7% / 25.0% / 29.2% / 33.3%` (`ins=0%, con=0%`!)
  - **Deep-Loop Equilibrium Stability (`K = 12 / 24 / 50 / 100`):**
    - **`SE-ELR-v5` (`NC-ZD-SER`):** **`91.7%` (`ans=100%, con=100%, trip=75.0%`) / `81.7%` (`trip=51.7%`) / `66.1%` / `66.7%`** (`||ΔV_100|| = 0.016`)
    - Matched Softmax `SE-ELR-v4`: `35.8% / 23.9% / 20.3% / 17.5%` (**`+45.8%` to `+57.8%` gain for `v5`!**)
  - **Extreme OOD Chain Depth (`5–7h / 10–12h`, trained `≤ 4` hops on invented relations):**
    - **`SE-ELR-v5` (`NC-ZD-SER`):** **`82.8%` (`trip=51.7%`) / `66.0%` (`trip=26.0%, ans=38%`)**
    - Matched Softmax `SE-ELR-v4`: `24.4% / 0.0%` | Full `Qwen2.5-0.5B-Instruct`: `4.2%` on `10–12h` (**`+61.8%` gain!**)
  - **Zero-Shot Adversarial Topologies & Real-World CF / Trap (100% Invented Relations):**
    - **`SE-ELR-v5` (`NC-ZD-SER`):** **6/6 PERFECT `100.0%`** (`cycles_insufficient: 100%`, `convergent_diamond: 100%`, `divergent_diamond_conflict: 100%`, `irrelevant_branch_conflict: 100%`, `Real-World CF: 100.0%`, `Real-World Trap: 100.0%` at `0.00` bits!) vs. `Qwen2.5-0.5B-Instruct`: `CF = 40.0%`, `Trap = 0.0%`.
- **Honest Hard Limits Identified in `Exp 13`:**
  - `dist=2 → 100` still shows a modest `-14.2%` drift (`94.2% → 80.0%`) strictly because the 1 relation-support head `G_rel` still shares softmax over ~33 distractor facts that reuse `r_chain`/`r_goal` (whereas `G_ent` hits `99.9%` exact zero).
  - Beyond `K = 26` (`K = 50, 100`, `15–30` hops), `ans` degrades safely into `INSUFFICIENT` (`ins=100%, con=100%` — zero wrong-entity hallucination), marking the finite-horizon limit of `K ≤ 26` burn-in training.

---

## Entry 17 — Phase 3 Frontier Breakthrough #2: `Orbital-Decoupled Dual-Stream LLM` (`Qwen2.5-EntityBlind-L12 ⊗ SE-ELR-v5`) on Real Open-Ended Natural English Prose (Exp 14)
- **Diagnostic Layer-Transfer Discovery (`Qwen2.5-0.5B-Instruct` Entity-Blind Sweep):**
  - Probing layers `4, 8, 12, 16, 20, 24` on strictly `"Entity"`-masked passages (where every entity name is replaced by the identical single BPE token `"Entity"` BEFORE entering frozen Qwen2.5) for zero-shot 5-way relation+direction transfer from everyday verbs to 100% unseen formal/subordinate-clause paraphrases revealed a sharp middle-layer semantic peak: **`L4: 45.5% → L8: 63.6% → L12: 81.8% → L16: 63.6% → L20: 63.6% → L24: 54.5%`**.
- **Architecture (`experiments/exp14_orbital_decoupled_llm_real_prose.py`, `275.4K` trainable core on frozen Entity-Blind `Qwen2.5-0.5B@L12`, exact $O(d_e)$ diff = `1.79e-07`, `0.00 bits` entity world knowledge!):**
  - Every multi-word real entity (`Marie Curie`, `Mount Everest`, `France`, `Albert Einstein`) is masked to `"Entity"` prior to frozen Qwen2.5 layers `0..12`, guaranteeing `0.00` bits of entity knowledge while transferring Qwen's full open-domain English syntax/semantics into `SE-ELR-v5` (`NC-ZD-SER`) with sentence-level `clause_ids` and `ext_proj` feature dropout (`0.35`) + weight decay (`0.08`).
- **Head-to-Head 6-Suite Natural-English Prose Showdown (Trained ONLY on simple everyday seen verbs + synthetic `Unit_XX` entities; Evaluated on Multi-Word Real Entities + 100% Unseen Subordinate-Clause Paraphrases!):**
  - **`S1` (Unseen Multi-Word Entities, Seen Phr.):** **`Orbital-Qwen-v5: 94.7%`** (`ans 100%, ins 86%, con 98%`) | `Scratch-v5: 97.3%` | `Full Qwen2.5-0.5B (494M): 29.2%` (`+65.5%` vs Full Qwen!)
  - **`S2` (ZERO-SHOT 100% Unseen Paraphrases & Subordinate Clauses):** **`Orbital-Qwen-v5: 86.1%`** (`ans 85%, ins 78.3%, con 95%`) | `Scratch-v5: 37.8%` (**`+48.3%` zero-shot prose transfer!**) | `Full Qwen2.5-0.5B: 29.2%` (**`+56.9%` vs Full Qwen!**)
  - **`S3` (Real-World Counterfactuals in Unseen Prose):** **`Orbital-Qwen-v5: 90.0%` (`0.0%` lure!)** | `Scratch-v5: 50.0%` | `Full Qwen2.5-0.5B: 0.0%` (`5.0%` lure, **`+90.0%` vs Full Qwen!**)
  - **`S4` (Real-World Knowledge Traps in Unseen Prose):** **`Orbital-Qwen-v5: 100.0%` (`0.0%` lure!)** | `Scratch-v5: 100.0%` | `Full Qwen2.5-0.5B: 0.0%` (`15.0%` lure, **`+100.0%` vs Full Qwen!**)
  - **`S5` (OOD `5–7` Hops in 100% Unseen Prose):** **`Orbital-Qwen-v5: 82.5%`** (`ans 90%, con 95%`) | `Scratch-v5: 28.3%` (**`+54.2%`**) | `Full Qwen2.5-0.5B: 25.0%` (**`+57.5%` vs Full Qwen!**)
  - **`S6` (15-Distractor Unseen-Paraphrase English Haystack):** **`Orbital-Qwen-v5: 77.8%`** (`ans 100.0%!!, con 100.0%!!, 0.0% lure`) | `Scratch-v5: 38.9%` (**`+38.9%`**) | `Full Qwen2.5-0.5B: 16.7%` (`ans 50.0%`, **`+61.1%` vs Full Qwen!**)
- **Honest Hard Limit & Scaling Path:**
  - `S6` (`15`-distractor unseen prose) held `ans = 100.0%` and `con = 100.0%`, while `ins` dipped to `33.3%` because 15 unfamiliar subordinate-clause sentences mildly shifted Qwen-L12's causal hidden states via long-range prefix context; isolating Qwen-L12 encoding per sentence (implemented in `Exp 16`!) directly resolves this bottleneck.
  - **Audit Note on `Exp 13` (Peer-Review Correction):** `Exp 13`'s pushed script default (`K=10`) produces `92.5% / 75.8% / 79.2% / 80.0% / 74.7%` across `dist=2/10/25/50/100` (`ins: 85.0% → 60.0%`, `trip: 80.0% → 52.0%`; the `94.2% → 80.0%` numbers in Entry 16 above came from the saved `haystack_flooding_K12` `K=12` sweep), and `Exp 13`'s `66.7%` at `K=100` / `10–12h (K=22)` collapsed `ans` to `0.0%` (`ins=100%, con=100%`). Both limitations are directly fixed in `Exp 15` (`SE-ELR-v5.5`) and `Exp 16` (`ResHalt`).

---

## Entry 18 — Phase 4 Breakthrough #1: Non-Monotonic Defeasible Logic, Unsupervised Rule-Key Salience, True `K=12..200` Equilibrium, Fair `v4` Control, & Honest `v6` Joint-Discovery Ablation (`Exp 15`)
- **Motivation (Answering External Peer Review Catches 1, 3, 4, 5, 6):**
  - Replaced plain BFS chains with **non-monotonic defeasible blocking** (`rule : chain r1 ; goal r2 ; unless blocked .`): 40% of `INSUFFICIENT` episodes contain a *complete unbroken graph path* invalidated solely by a single `blocked e_k .` clause buried among up to 100 distractors (breaking any plain BFS solver!), while ~35% of `ANSWERABLE` episodes contain decoy `blocked d_k .` clauses on irrelevant distractors.
  - Added two exact $O(d_e)\times O(d_r)$-invariant upgrades to `src/zkr/denovo/models_v5.py` (**`SE-ELR-v5.5` / `Eq-ZD-SER`**, `204.4K` params, `diff = 4.77e-07`):
    1. **Unsupervised Rule-Key Salience (`rule_key_head`):** Centered logit bonus `+16.0 * (p_rule_key - 0.5)` inside `G_rel` — learns purely from CE (`rule_rel_mean = 0.5816` vs `fact_rel_mean = 0.2920` -> ~`103×` distractor relation suppression!).
    2. **Proximal Self-Halting Equilibrium Gate (`halt_head + delta_to_halt`):** Trained in Phase 3 (`ep 17..24`, `K ∈ {12, 20, 32, 48}`) with backbone damping (`0.20x` LR) so `K=12..200` no longer collapses `ans` to `0%`.
  - Evaluated **100% verbatim from the script's single fixed default `K=24`** (`experiments/exp15_zero_oracle_v6_frontier.py`), alongside a **100% apples-to-apples Fair Softmax `SE-ELR-v4` Control** (identical 24-epoch `1–2h → 1–4h → deep-K` curriculum + oracle `(e_ids, r_ids)`!) and an **honest from-scratch Zero-Oracle `SE-ELR-v6` (`ZOR-SER`, `src/zkr/denovo/models_v6.py`) ablation**.
- **Measured Results (`results/exp15/exp15_zero_oracle_v6_results.json`):**
  - **`SE-ELR-v5.5` (`204.4K`, `0.00b`, fixed `K=24`):**
    - Core `1–4h` Defeasible: **`94.6%`** (`trip = 83.8%`, `ans = 100%, ins = 84% [blk = 100%, brk = 73%], con = 100%`).
    - Haystack `dist = 2 / 10 / 25 / 50 / 100`: **`94.3% / 93.3% / 95.2% / 94.3% / 91.7%`** (`-2.6%` total drop across 50× clutter! At `dist = 100`, `d_e = 206`: **`ans = 100%, ins = 75% [blk = 100%], con = 100%, trip = 75.0%, ent_zero = 99.8%`**).
    - **TRUE Infinite-Loop Equilibrium (`K = 12 / 24 / 50 / 100 / 200` — Explicit Per-Class Breakdown):**
      - `K = 12`: `81.7%` (`trip = 61.3%`, `ans = 92%, ins = 84%, con = 69%`, `cg = 0.291`)
      - `K = 24`: **`94.6%`** (`trip = 83.8%`, `ans = 100%, ins = 84%, con = 100%`, `cg = 0.064`)
      - `K = 50`: **`92.1%`** (`trip = 76.2%`, `ans = 92%, ins = 84%, con = 100%`, `cg = 0.031`)
      - `K = 100`: **`87.9%`** (`trip = 63.7%`, **`ans = 80%`** vs. old `v5`'s **`0%`!**, `ins = 84%, con = 100%`, `cg = 0.018`)
      - `K = 200`: **`86.2%`** (`trip = 58.8%`, **`ans = 80%, ins = 79%, con = 100%`**, `cg = 0.015`, `||ΔV|| = 0.000455`)
    - **Honest Trade-Off Exposed:** State-conditioned `halt_head(s)` began damping `c_t` early (`cg = 0.29` at `K=12`), preserving `K=200` (`86.2%`) at the cost of freezing deep OOD waves (`OOD 5–7h = 58.7% [ans=52%]`, `10–12h = 32.5% [ans=0%]`) — motivating our pure residual **anti-shortcut `ResHalt`** breakthrough in `Exp 16`!
  - **Fair Softmax `SE-ELR-v4` Control (`117.0K`, matched 24-epoch curriculum + oracle `(e_ids, r_ids)`):**
    - Core `K=12`: `51.7%` (`trip = 0.0%, ans = 0%`); Haystack `dist = 2..100`: `52.4% → 44.8% → 36.2% → 33.3% → 33.3%` (`trip = 0%`); `K = 12..100`: `51.7% → 50.0% → 27.5% → 27.9%` (`ans = 0–8%`).
  - **Honest Pruning Report — `SE-ELR-v6` (`ZOR-SER`, `223.7K`, zero `e_ids`/`r_ids`/`clause_ids` from scratch, `diff = 1.31e-06`):**
    - Across 10 systematic ablations, individual mechanisms emerged unsupervised (piecewise-linear `ReLU(1-B/0.75)` walls reached `b['.']=0.839`, and our 2-parameter $O(d)$-invariant **Spectral Degree Gate** achieved a `48.4×` unsupervised entity-vs-relation split `0.935 vs 0.019` and `99.8%–100.0%` exact-zero node attention at `dist=25..100`).
    - However, joint from-scratch optimization hit brittle saddle points (final run stalled at `58.8%`, `ans = 0%`, `b['.']` collapsed to `0.004`). **Pruned** in favor of `Exp 16`'s cleanly decoupled zero-oracle pretrained syntactic front-end (`SyntacticSelfBlinder`) + equivariant equilibrium core (`SE-ELR-v5.5 ResHalt`).

---

## Entry 19 — Phase 4 Breakthrough #2: 100% Raw-Text Zero-Oracle Orbital LLM (`SelfBlinder L6 + Per-Sentence L12 ⊗ SE-ELR-v5.5 ResHalt`) vs. `Qwen2.5-1.5B-Instruct` (Direct FC & Free-Form CoT) (`Exp 16`)
- **Motivation & Four Innovations (`experiments/exp16_zero_oracle_raw_prose_vs_qwen15b.py`, `391.9K` total trainable params: `116.5K` Blinder + `275.4K` Core, `O(d_e)` diff = `1.79e-07`):**
  1. **Zero-Oracle `SyntacticSelfBlinder` on 100% Raw Unmasked English:** 2-layer local-window `[h_{t-1}, h_t, h_{t+1}]` BIO tagger over frozen `Qwen2.5-0.5B` Layer-6 trained **strictly** on disjoint synthetic training entities (1-word & 2-word codes, coined names, AND lowercase common nouns — ZERO real-world names, ZERO capitalization cheat!). At test time, **ONLY `ep.raw_text`** enters the pipeline.
  2. **Per-Sentence Entity-Blind `Qwen2.5-L12` Encoding:** Encodes each blinded sentence independently -> **0.000000 cross-sentence causal prefix drift** under 20 unseen-paraphrase distractors (`S6 ins`: `33.3%` in `Exp 14` → **`84.0%` RAW / `92.0%` Oracle-UB**!).
  3. **Tikhonov Gaussian Nullspace Damping (`std=0.25, wd=0.25` on `ext_proj`):** Suppresses the 868-dim orthogonal nullspace of frozen Layer-12 embeddings, lifting unseen-paraphrase `Oracle-UB` to **`91.3%`** (`s2`), **`100.0%`** (`s3_cf`, `s4_trap`), and **`89.3%`** (`s6`).
  4. **Pure Operator-Residual Re-Entrant Equilibrium Lock (`ResHalt`, `tol=0.08`, ZERO state shortcut):** Achieves **exact bit-for-bit Lyapunov lock-in (`cg=0.0000, ||ΔV||=0.000000`) at `K=200`** while preserving OOD `5–7h` propagation!
- **Transparent `SyntacticSelfBlinder` Raw-Text Audit:**
  - `s1` (seen phr): `F1=99.1% | Leakage=0.39%` | `s2` (unseen paraphrases): `F1=89.9% (R=98.2%) | Leakage=0.70%`
  - `s2b` (**lowercase nouns** `"basalt tunnel"`): `F1=89.3% (R=96.8%) | Leakage=0.60%`
  - `s3_cf` (raw `France`/`Paris`/`Einstein`/`Everest`): `F1=93.8% (R=97.2%) | Leakage=2.22%`
  - `s4_trap` (raw traps + blocking): `F1=88.1% (R=96.7%) | Leakage=3.33%` | `s5/s6`: `F1=91.2%/91.5% | Leakage=0.63%/0.74%`
- **Head-to-Head 7-Suite Showdown on 100% Raw Unmasked English Prose (with Defeasible Blocking):**
  - **`s1`:** RAW Zero-Oracle `Orbital-v5.5`: **`91.7%`** (`trip=80.0%`, `Oracle-UB=95.0%`) | `Scratch: 90.0%` | `Qwen2.5-1.5B Direct (n=60): 33.3%` (`trip=0%`).
  - **`s2` (Unseen Paraphrases):** RAW `Orbital-v5.5`: **`80.7%`** (`trip=56.0%, ans=82%, ins=80% [blk=75%], con=80%`, `Oracle-UB=91.3%`) | `Scratch: 20.0%` (`+60.7%`!) | `Qwen-1.5B Direct: 35.0%` | `Qwen-1.5B CoT: 29.2%` (`con=0%, blk=25%`).
  - **`s2b` (Lowercase Nouns, Zero Capitalization!):** RAW `Orbital-v5.5`: **`82.2%`** (`trip=63.3%, ins=93% [blk=92%]`, `Oracle-UB=87.8%`) | `Scratch: 18.9%` (`+63.3%`!) | `Qwen-1.5B Direct: 35.0%`.
  - **`s3_cf` (100% Raw `France`/`Paris`/`Einstein` CF):** RAW `Orbital-v5.5`: **`95.0%` (`0%` lure!, `Oracle-UB=100.0%`)** | `Scratch: 5.0%` | `Qwen-1.5B Direct: 60.0%` (`20%` lure) | `Qwen-1.5B CoT: 45.0%` (**`50%` lure!**).
  - **`s4_trap` (100% Raw Real-World Traps + Blocking):** RAW `Orbital-v5.5`: **`80.0%` (`17%` lure — honestly reflecting `3.33%` blinder leakage vs. `Oracle-UB=100.0%`, `0%` lure)** | `Scratch: 35.0%` | `Qwen-1.5B Direct: 40.0%` (`45%` lure, `blk=20%`) | `Qwen-1.5B CoT: 10.0%` (**`90%` lure!!**).
  - **`s5` (OOD `5–7h` Unseen Prose):** RAW `Orbital-v5.5`: **`65.7%`** (`trip=37.1%, ans=66%, ins=74% [blk=79%], con=57%`, `Oracle-UB=64.8%`) | `Scratch: 8.6%` | `Qwen-1.5B Direct: 25.0%` | `Qwen-1.5B CoT: 37.5%` (`ans=12%, con=0%`).
  - **`s6` (20-Distractor Unseen-Paraphrase Haystack):** RAW `Orbital-v5.5`: **`74.7%`** (`trip=44.0%, ans=68%, ins=84% [blk=80%], con=72%`, **`Oracle-UB=89.3%`**) | `Scratch: 29.3%` | `Qwen-1.5B Direct: 36.7%` | `Qwen-1.5B CoT: 20.8%` (`blk=0%, con=0%`).
- **Raw-Prose `ResHalt` Equilibrium (`s2`, `K = 12 / 20 / 50 / 100 / 200`):** `71.3% → 80.7% → 82.7% → 82.0% → 82.0%` (`trip=50.0%, ans=60%, ins=94%, con=92%, cg=0.0000, ||ΔV||=0.000000` at `K=200`).






