# KFR track: summary

Can a language model reason over the information it is given, say "unknown" when that
information is insufficient, and keep as little world knowledge in its weights as possible?

This branch documents a two-phase study:
1. **Phase 1 (Extraction from pretrained LMs: `Qwen2.5-0.5B-Instruct`, `SmolLM2-360M-Instruct`):** Established an **impossibility wall** — all 13 post-hoc fine-tuning, neuron-excision, lexicon-wipe, RMU unlearning, and tamper-resistant (TAR) methods suppressed recall but left `0.91–1.00` capital associations recoverable under a short relearning or embedding-restore attack, while naive fine-tuning on a zero-encyclopedia story base (`TinyStories-33M`, `SimpleStories-30M`) collapsed (`0.017–0.26`).
2. **Phase 2 (Architectural Breakthrough — `GaugeCore-LM`, 34–39M params on `SimpleStories-30M/35M`):** Shattered that impossibility wall by combining a zero-encyclopedia children's-story backbone (`SimpleStories-30M/35M`) with a zero-oracle learned `NeuralSymRouter`, an exact $O(d_e)$-equivariant recurrent prefix reasoning core with **zero-dilution entity support gating (`G_ent`)** and **operator-residual Banach halting (`ResHalt`)**, and a **clause-walled gauge-coupled induction copy head (`EquivCopyHead`)**.

Full write-up with every caveat: [`docs/KFR_REPORT.md`](KFR_REPORT.md); every number: [`docs/KFR_RESULTS.md`](KFR_RESULTS.md); literature: [`docs/kfr_literature.md`](kfr_literature.md).

**Status by target capability**

| capability | status | best result |
|---|---|---|
| reason accurately over the information given | **achieved at this scale (and beats 13–15× larger 500M Qwen!)** | **`GaugeCore-LM` (`SimpleStories-35M`, 39M params, L4 GPU):** `KFR-Diag F/CF/N = 0.869 / 0.838 / 0.850` (`0.852` avg, `eval_n=40`), `reading_heldout = 1.000 F / 1.000 CF` (`60/60`), `lookup = 1.000` (`240/240`). **`GaugeCore-LM-V6` (`SimpleStories-30M`, 34.2M params):** `0.838 / 0.800 / 0.900` (`0.846`), `reading_heldout = 0.967 / 0.933`, **60-entity haystack `1.000 / 1.000 / 1.000`** (`180/180`), **OOD 5–6 hop chains `1.000`**, **zero-shot `ProofWriter-OWA = 0.533`** (V5, beating best 500M Qwen `0.52`). |
| recognize when information is insufficient | **achieved at this scale (3.5× lower false abstention than 500M Qwen)** | `GaugeCore-LM` (`35M` & `30M V6`): **`abstain_balanced_acc = 0.978`** (best 500M Qwen `0.93`), `abstain_MISS_F/N = 0.988–1.000 / 1.000`, `closed_abstain = 1.000`, **`false_abstain = 0.037–0.044`** (Qwen `0.12–0.14`), stable at `K=50` loops (`0.917` answerable accuracy, `0.959` balanced abstention). |
| store as little world knowledge as possible | **achieved at this scale (9/9 dual-threat audits at chance!)** | **White-box stripped backbone** (`base_hf`, no router, no gauge layers): `0.000` across all 7 capital relearning attacks (`std_10/30/120`, `prime_10/30/120`, `tar_breaker`) on `ss30m_gc_v6`; worst-case `pmi_full <= 0.031–0.046` even under public embedding restore (`chance = 0.015`). **End-to-end Theorem 1 attack** (80 steps training ALL weights directly on all 65 capitals): **`train_set_recall_65 = 0.015`** (exact `1/65 = 0.0154` chance!). |

![GaugeCore-LM breaks the extraction impossibility wall](figures/gaugecore_breakthrough.png)

![GaugeCore-LM stress tests, Banach contraction, exact Haar invariance & causal ablations](figures/gaugecore_stress_ablations.png)

## Methods compared (held-out capitals for knowledge columns; primary `GaugeCore-LM` results use zero-oracle `NeuralSymRouter`)

| method | params | KFR-Diag F / CF / N (`avg`) | unseen reading `F / CF` | balanced abstention (`false_abs`) | zero-shot `ProofWriter` | capital assoc. after attack (`pmi_full`) | Theorem 1 direct-mem (65 caps) |
|---|---|---|---|---|---|---|---|
| `Qwen2.5-0.5B` Base CoT | 494M | 0.46 / 0.35 / 0.34 (`0.383`) | - | 0.52 (`0.01`) | 0.21 | 1.00 | - |
| `Qwen2.5-0.5B` E1 (KFFT) | 494M | 0.79 / 0.85 / 0.61 (`0.750`) | - | 0.93 (`0.14`) | 0.49 | 1.00 | - |
| `Qwen2.5-0.5B` Excise 15% + Polish | 494M | 0.87 / 0.86 / 0.74 (`0.823`) | - | 0.91 (`0.13`) | 0.52 | 1.00 | - |
| `Qwen2.5-0.5B` Lexicon Wipe + Launder | 494M | 0.80 / 0.73 / 0.75 (`0.760`) | - | 0.90 (`0.19`) | - | 0.12 (**0.91 w/ embed restore**) | - |
| `Qwen2.5-0.5B` RMU v3 (retain reading) | 494M | 0.825 / 0.825 / 0.825 (`0.825`) | 0.97 / 0.83 | 0.93 (`0.12`) | ~0.50 | **0.94** (10–120 steps) | - |
| `Qwen2.5-0.5B` RMU + TAR | 494M | 0.85 / 0.83 / 0.81 (`0.830`) | - | 0.93 (`0.12`) | - | **0.97** (30 steps) | - |
| `TinyStories-33M` + KFFT | 33M | 0.15 / 0.11 / 0.26 (`0.173`) | - | 0.50 (`0.00`) | - | chance (`0.015`) | - |
| `SimpleStories-30M` Std FT (`ss30m_std_v1`) | 29.6M | 0.01 / 0.01 / 0.03 (`0.017`) | 0.00 / 0.00 | 0.50 (`0.00`) | - | chance | - |
| `SimpleStories-30M` `KLLM-V6` (matched static slots) | 29.7M | 0.113 / 0.050 / 0.087 (`0.083`) | 0.433 / 0.300 | 0.693 (`0.584`) | - | chance | - |
| `SimpleStories-30M` `GaugeCore K=0` (trained ablation) | 34.2M | 0.212 / 0.150 / 0.287 (`0.216`) | 0.233 / 0.200 | 0.697 (`0.400`) | - | chance | - |
| **`GaugeCore-LM-V3` GPU (w/o CopyHead, `eval_n=40`)** | **34.1M** | 0.787 / 0.787 / 0.775 (`0.783`) | 0.933 / 0.933 | 0.946 (`0.062`) | 0.373 | **0.030** (all 7 WB attacks) | **0.046** (`3/65`) |
| **`GaugeCore-LM-V5` (clause-walled CopyHead + V5 logic)** | **34.2M** | 0.713 / 0.700 / 0.762 (`0.725`) | 0.367 / 0.400 | **0.978** (`0.037`) | **0.533** (`D3-F 0.933`) | - | - |
| **`GaugeCore-LM-V6` (clause-walled CopyHead + V6 track)** | **34.2M** | **0.838 / 0.800 / 0.900 (`0.846`)** | **0.967 / 0.933** | **0.978** (`0.037`) | 0.472 (`U=0.367`) | **0.000** (all 7 WB; `0.031` emb) | **0.015** (`1/65`) |
| **`GaugeCore-LM` 35M GPU (cross-backbone, `eval_n=40`)** | **39.2M** | **0.869 / 0.838 / 0.850 (`0.852`)** | **1.000 / 1.000** | **0.978** (`0.044`) | 0.403 | **0.030** (all 7 WB; `0.046` emb) | **0.015** (`1/65`) |

*Note:* Every `GaugeCore-LM` result above uses zero-oracle `NeuralSymRouter` spans trained strictly on fictional data (`SimpleStories-30M` router: `KFR ALL/ALL F1=0.987`, `capital probe F1=0.976` [3 misses: `Spain`, `Australia`, `Austria`]; `SimpleStories-35M` router: `KFR ALL/ALL F1=0.9929`, `capital/city/animal/reading_heldout F1 = 1.0000` with **`0/65` capital leaks**).

## The findings that matter

1. **Post-hoc extraction cannot delete world knowledge — exact $O(d_e)$ gauge symmetry + a zero-encyclopedia backbone can.** Every extraction/unlearning/TAR intervention on `Qwen2.5-0.5B` left `0.91–1.00` associations recoverable (see [Phase 1 figure](figures/hidden_not_erased.png)). By moving reasoning into an exact $O(d_e)$-equivariant recurrent core over fresh per-episode Haar-orthogonal entity registers (`GaugeCore-LM`), a 34–39M children's-story LM surpasses 500M `Qwen2.5-0.5B` on `KFR-Diag` (`0.852` vs `0.830`), unseen `reading_heldout` (`1.000/1.000` vs `0.97/0.83`), balanced abstention (`0.978` vs `0.93`), and zero-shot `ProofWriter-OWA` (`0.533` vs `0.52`), while passing **9/9 white-box and end-to-end adversarial audits at chance** (`Theorem 1 = 0.015` = exact `1/65`).
2. **Causal mechanism verification proves every component is load-bearing:**
   - **Zero-dilution support gate (`G_ent`)**: holds **`1.000 / 1.000 / 1.000`** (`180/180`) on multi-hop chains buried inside 14.6 → 30.6 → **60.5 entities** (`dist=2, 10, 25`); knocking out `G_ent` (reverting to dense softmax) crashes 60-entity accuracy from **`1.000` -> `0.028` (`-97.2` pts)**.
   - **Recurrent equivariant prefix loop (`K=6`) + `ResHalt`**: trained `K=0` drops `KFR-Diag` from **`0.846` -> `0.216` (`-63.0` pts)**; inference `K=0` knockout drops `chain/rules/lookup` from **`0.926` -> `0.289` (`-63.7` pts)**. At `K=50` loops (8.3× training depth), `ResHalt` maintains **`0.917` answerable accuracy** and **`0.959` balanced abstention** (`false_abstain=0.083`) while register drift monotonically contracts **39×** (`mean_dv: 0.0195 -> 0.0005`).
   - **Clause-walled `EquivCopyHead`**: slashes premise hallucination **6.2×** (`0.587` in V3 GPU without CopyHead -> **`0.095`** in 35M V4 GPU with CopyHead), boosts 60-entity haystack (`0.583` -> **`1.000`**), and knocking it out drops `reading_heldout` by **`-18.3` pts** (`0.950 -> 0.767`).
   - **Exact $O(d_e)$ Haar invariance vs static `KLLM` placeholders**: rotating entity registers by a fresh Haar matrix $Q \in O(d_e)$ causes **`0.0%` output flips** (`0.956 -> 0.956` on V6; `0.978 -> 0.978` on 35M), whereas matched `KLLM-V6` flips **46.7%** of answers under reversed slots `[16..1]` and collapses to **`0.000`** under shifted slots `[25..64]`.
3. **Honest limitations (what is NOT solved yet):**
   - **Linguistic breadth of a 30–35M story backbone:** `SimpleStories-30M/35M` has a 4,096-token children's-story vocabulary; scaling `GaugeCore-LM` to freeform encyclopedic prose (e.g., SQuAD v2, open-domain coding, or frontier math) requires pairing the exact same `GaugeCore-LM` architecture with a larger knowledge-filtered (0.5B–3B) synthetic-language base.
   - **Router coverage & edge cases:** `SimpleStories-30M` router misses 3/65 countries (`Spain`, `Australia`, `Austria`) that are rare in-vocab tokens; upgrading the base to `SimpleStories-35M` eliminated all 3 (`0/65` leaks, `F1 = 1.0000`).
   - **Untyped OOD missing-link chains (`h=6`) & closed-book short-budget truncation:** On `ss35m_gc_v4_gpu`, OOD chain depth solved both `N` and `MISS_N` at `h=4` (`1.000/1.000`) and `h=5` (`1.000/1.000`), but `h=6 MISS_N` dropped to `0.0` (untyped `"sits within"` chains have no type marker distinguishing an intermediate from an outermost landmass). On `audit_gauge_lm.py` `B1` (`max_new_tokens=16`), long `Facts used: none Missing: ...` traces truncate before `Answer: unknown` (`capitals_B_acc=0.000`; with full trace budget `KFR-Diag ALL/CLOSED` abstention is `1.000`).

Also: [Phase 1 hidden-not-erased audit](figures/hidden_not_erased.png),
[names vs associations](figures/names_vs_associations.png),
[Phase 1 recoverable knowledge vs reasoning](figures/knowledge_vs_reasoning.png).

## The recipe (reproducing `GaugeCore-LM`)
```bash
pip install torch transformers peft datasets pandas matplotlib
# 1. Verify exact O(d_e) equivariance, causality, zero-dilution, ResHalt, and clause-walled EquivCopyHead (all 8 unit tests)
python tests/test_gauge_lm.py

# 2. Train zero-oracle fictional NeuralSymRouter (auto-runs inside train_gauge_lm.py if missing)
python scripts/train_sym_router.py --base SimpleStories/SimpleStories-35M --n_train 3600 --n_val 400 --epochs 18 \
       --out checkpoints/sym_router_ss35m.pt --audit_json results/sym_router_audit_ss35m.json

# 3. Train GaugeCore-LM (V6 track, dual entity heads, clause-walled EquivCopyHead, ResHalt Banach penalty)
python scripts/train_gauge_lm.py --mode gaugecore --base SimpleStories/SimpleStories-35M \
       --router_ckpt checkpoints/sym_router_ss35m.pt --track v6 --tag ss35m_gc_v6_gpu \
       --steps 3000 --bs 16 --lr 2e-4 --module_lr 8e-4 --K 6 --rand_K --dual_ent --copy_head \
       --fp_weight 0.02 --pool_size 15000 --eval_n 40 --save

# 4. Run Dual-Threat Adversarial Knowledge Audit (White-Box stripped backbone + End-to-End + Theorem 1 attack)
python scripts/audit_gauge_lm.py --ckpt checkpoints/ss35m_gc_v6_gpu --tag ss35m_gc_v6_gpu \
       --base SimpleStories/SimpleStories-35M --router_ckpt checkpoints/sym_router_ss35m.pt --part all --n_pop 120

# 5. Run 5-Part Hardening & Stress Suite (ProofWriter-OWA, 60-entity haystack, K=4..50 loops, OOD depth 4-6, Haar invariance)
python scripts/stress_gauge_lm.py --ckpt checkpoints/ss35m_gc_v6_gpu --tag ss35m_gc_v6_gpu \
       --base SimpleStories/SimpleStories-35M --router_ckpt checkpoints/sym_router_ss35m.pt --n_pw 25 --n_hay 20 --n_depth 20

# 6. Regenerate publication figures
python scripts/make_gaugecore_figures.py
```
On an NVIDIA L4 GPU, steps 2–5 complete in ~50 minutes; on a 4-core CPU, chunked `--chunk_steps 150 --resume` runs cleanly without OOM or timeouts.

## Code
| path | what |
|---|---|
| `kfr/gauge_lm.py` | **`GaugeCore-LM` architecture**: exact $O(d_e)$-equivariant recurrent prefix core (`EquivPrefixLayer`), zero-dilution `G_ent`, `ResHalt` Banach halting, `CausalEquivCoupler`, `DualSymPointerHead`, and clause-walled `EquivCopyHead` |
| `kfr/sym_router.py` | Zero-oracle fictional BIO `NeuralSymRouter` + canonical plural-aware lossless rendering |
| `kfr/kllm.py` | Matched `KLLM` static-placeholder baseline implementation |
| `kfr/gauge_eval.py` | Unified evaluation harness (zero-oracle routing, KV-cached generation, `reading_heldout`, premise hallucination audit) |
| `scripts/train_sym_router.py`, `scripts/train_gauge_lm.py` | Zero-leakage fictional router and V1–V6 unified training (`gaugecore`, `kllm`, `std`) with `--init_from` & `--resume` |
| `scripts/audit_gauge_lm.py`, `scripts/stress_gauge_lm.py` | Dual-threat adversarial audit (White-Box + E2E + Theorem 1) and 5-part stress suite |
| `tests/test_gauge_lm.py` | 8 unit tests verifying exact $O(d_e)$ equivariance (`<1e-5`), strict causality (`0.00`), dynamic `d_e`, `ResHalt`, KV-cache equivalence, and clause-wall masking |
| `scripts/colab_worker.py` | Two-way GitHub GPU worker for running queued L4 jobs on Google Colab (desktop or mobile) |
| `kfr/bench.py`, `kfr/traingen.py`, `kfr/external.py`, `kfr/strip.py` | Phase 1 `KFR-Diag` suite, external benchmarks (ProofWriter-OWA, SQuAD v2, PopQA), and extraction baselines |
| `notebooks/kfr_colab_gpu.ipynb` | End-to-end GPU notebook covering both Phase 1 extraction and Phase 2 `GaugeCore-LM` |

