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
  - **`D3a_Slot_Looped` (219.1K params) — PRUNED:** Random register-slot permutation fed into a *non-equivariant* Transformer achieves `K_bits = 0.00b`, **but collapses to mostly abstaining** (`train = 41.5%`, `ID = 40.6%`, `CF = 0.0%`, `Trap = 100.0%`, `triplet = 0.0%`). *Lesson:* Naive random symbol embeddings drown non-equivariant QKV/MLP layers in permutation noise; **true architectural $O(d_e)$ equivariance is required!**
