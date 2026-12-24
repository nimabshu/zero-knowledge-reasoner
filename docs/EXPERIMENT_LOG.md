# Experiment Log (Chronological & Honest)

Every experiment run, diagnostic artifact caught, dead end pruned, and result verified is logged here.

---

## Entry 0 — Initial Baseline Sanity Check & Artifact Catch (Track 1)
- **Setup:** Initial zero-shot multi-token nonce-word suite (`Zorp`, `Oria`, `Blik`) run on `HuggingFaceTB/SmolLM2-135M-Instruct`.
- **Failure / Artifact Caught:**
  - `SmolLM2-135M-Instruct` got `K_heldout = +10.33 bits (95.5%)`, `Syntax = 86.7%`, **but only `R_abs = 12.5%` (below 25% chance!)** while `R_cf = 45.8%`.
  - **Root cause:** (1) Multi-token nonce strings (`" Oria"` -> 2–3 BPE tokens) suffered severe BPE length/tokenization bias against single-token `" Unknown"` under zero-shot prompting; (2) zero-shot 135M model didn't follow the bare `Answer:` format reliably; (3) multi-token continuations prevented the single-pass prompt optimization, slowing evaluation to ~52s per surgery.
- **Fix applied:** Upgraded `src/zkr/benchmarks/reasoning_suite.py` to single-token abstract symbols (`A`–`Z`, disjoint from 2-shot exemplar symbols `P`–`T, M, N`) with a clean 2-shot answerable+unanswerable format header.
- **Verification (Track 2 O(d_e) Equivariance Proof):** Tested `EquivariantTwoStreamLoopedReasoner` under random orthogonal rotations $Q \in O(d_e)$ across 6 recurrent loops:
  - `max |logits(R) - logits(R Q^T)| = 3.58e-07` (exact float32 machine-precision invariance -> **provably 0.00 bits** of entity fact storage).
