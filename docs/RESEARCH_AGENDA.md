# Research Agenda: Knowledge-Free / Minimal-Knowledge Reasoning Language Models

## 1. Core Problem Statement

Modern large language models conflate two fundamentally different functions inside the same parameter matrices:
1. **Parametric World Memory** — storing massive, mutable, contingent associations about named entities, dates, geography, history, and trivia (~2 bits per parameter across MLP key–value memories; Allen-Zhu & Li, ICLR 2025).
2. **Algorithmic & Epistemic Reasoning** — composing premises given in context, resolving logical/relational/quantitative constraints, overriding priors under counterfactual hypotheses, and recognizing when available evidence is insufficient or contradictory.

Conflating these two creates four coupled pathologies:
- **Parametric Interference (Prior Leakage):** Entity mentions activate memorized associations that override contradictory or hypothetical context (*FaithEval*, *ConFiQA*, *Twin Worlds* 2026).
- **Over-Commitment / Hallucination on Missing Info:** Standard LMs exhibit an *accumulate-yet-undercorrect* pattern (*Commit-Abstain Circuit*, NeurIPS 2026), where early layers commit to memorized/plausible completions and later layers fail to overturn them when evidence is missing.
- **Bloat & Capacity Waste:** Hundreds of billions of parameters exist largely to store static encyclopedia lookup tables rather than reasoning algorithms.
- **Unfaithful Benchmark Scores:** High accuracy on standard QA/reasoning benchmarks frequently masks retrieval shortcuts (*Tracing Knowledge and Reasoning in LLMs*, 2026).

**Goal:** Discover and rigorously test principled mechanisms—both via **extraction/surgery on existing pretrained LLMs** and **de novo architectures & training objectives**—to obtain a language model that:
1. Reasons accurately and deeply over provided context.
2. Reliably recognizes insufficient or contradictory information (calibrated abstention without shortcuts).
3. Stores **as little contingent world knowledge in its weights as possible** (verified behaviorally, via log-probability margins, and information-theoretically).

---

## 2. Frontier Literature Synthesis & Questioned Assumptions

| Research Thread | Key Frontier Findings (2023–2026) | Hidden Assumption We Question |
|---|---|---|
| **Knowledge Capacity & Localization** | Allen-Zhu & Li (*Physics of LMs* 3.1–3.3, ICLR 2025): factual storage scales at ~2 bits/param; Geva et al. / Meng et al.: MLPs act as key–value memories; *Decoupling Knowledge and Reasoning* (2025/2026): knowledge concentrates in lower/middle layers, reasoning in upper layers. | **Q1:** Are MLPs *purely* knowledge stores? *Procedural Pretraining* (arXiv:2601.21725) shows MLPs also encode syntax/morphology! Blindly pruning or truncating MLPs may hit a hard **entanglement wall** rather than cleanly separating knowledge from reasoning. |
| **Spectral & Weight-Level Surgery** | *LASER* (Sharma et al., 2024) & *How Truncating Weights Improves Reasoning* (OpenReview): truncating high-order SVD components of deep MLPs suppresses noisy global associations and can improve reasoning; *V-NERVE* (arXiv:2612.36559): single FFN neurons modulate verbatim memorization. | **Q2:** Does low-rank SVD actually *erase* world knowledge, or does it merely denoise frequent bigram priors while leaving core factual associations intact in top singular vectors? Conversely, can **Contrastive Knowledge-Nullspace Projection (KNP)** surgically remove factual directions while sparing reasoning directions? |
| **Faithful SLM Mid-Training** | *OCC-RAG* (arXiv:2606.00683, 2026): 0.6B/1.7B SLMs mid-trained on 3M evidence-anchored + refusal traces match 2–6× larger LLMs; *PFaithBench* (arXiv:2610.07894): highlights over-answering vs. over-abstention and shows mismatched sources create dataset shortcuts. | **Q3:** Does behavioral faithfulness fine-tuning actually *remove* world knowledge from weights, or only mask it behind a fragile refusal policy (leaving log-prob factual margin $\Delta_{\text{fact}} \gg 0$)? |
| **Abstention Mechanisms & Equivariance** | *Commit-Abstain Circuit* (NeurIPS 2026, arXiv:2609.32964): ~5.2% of components drive commit vs. abstain; *AbstentionOPSD* (arXiv:2611.36016): commitment threshold is domain-general; *Twin Worlds* (EMNLP 2026, arXiv:2608.28018): entity-substitution equivariance violations expose ungrounded parametric priors at inference time. | **Q4:** *Twin Worlds* checks equivariance *post-hoc* across multiple forward passes on a knowledge-laden LLM. What if **entity equivariance is enforced inside the architecture itself** so contingent world facts literally cannot be stored (0.00 bits) and every forward pass is equivariant by construction? |
| **Recurrent-Depth / Tiny Recursive Models** | *TRM* (Jolicoeur-Martineau, 2025): 7M params hits 45% ARC-AGI-1; *SE-RRM* (ICML 2026, arXiv:2603.02193): symbol-equivariant axial-recurrent 2M-param model extrapolates Sudoku 9×9 → 25×25; *Retrofitting Recurrent Depth* (arXiv:2608.11233): latent recurrence extrapolates depth 1.5× better than CoT scratchpads. | **Q5:** SE-RRM operates on fixed 2D puzzle grids (Sudoku/ARC). Can we bring **architectural symbol equivariance + recurrent depth + calibrated epistemic abstention** into a **sequence/language reasoning model**, and where does pure symbol equivariance break on natural language? |

---

## 3. Operationalizing the Boundary: Linguistic Competence vs. Contingent World Knowledge

A key conceptual pitfall is treating all knowledge as monolithic. Stripping *all* parametric structure strips grammar and logical connectives, leaving an unusable model. We explicitly distinguish three tiers:

1. **Tier 0 — Structural / Logical / Syntactic Competence (KEEP):** Grammar, logical connectives (`if`, `not`, `all`, `only`, `and`, `or`), comparatives (`>`, `<`, `same`, `different`), counting/arithmetic operators, discourse roles, and epistemic states (`ANSWERABLE`, `INSUFFICIENT`, `CONTRADICTION`).
2. **Tier 1 — General Relational Semantics (MEASURE TRADE-OFF):** Domain-general conceptual axioms (e.g., *"a parent is older than their child"*, *"if X is inside Y and Y is inside Z then X is inside Z"*). Can be either explicitly supplied in context or learned as entity-free relational schemas.
3. **Tier 2 — Contingent World Facts (MINIMIZE TO ~0 BITS):** Arbitrary entity-specific bindings (*"Capital(France) = Paris"*, *"Born(Einstein) = Ulm"*, *"Symbol(Gold) = Au"*).

---

## 4. Evaluation Philosophy: Measuring Reasoning & Knowledge Without Self-Deception

Every model (pretrained or de novo) is evaluated on **four orthogonal diagnostic axes**:

1. **Pure In-Context Multi-Hop Reasoning (`R_abs`)**: Deductive chains, branching trees, negation, relational composition, and quantitative constraints over **novel/nonce entities** (eliminates memorization shortcuts).
2. **Counterfactual Override & Interference Gap (`R_cf`, `Gap_cf = R_abs - R_cf`)**: Identical reasoning problems instantiated with **real-world entities assigned counterfactual facts** (*"Suppose Paris is the capital of Germany..."*). Measures parametric interference directly.
3. **Pairwise Minimal-Ablation Abstention & Real-World Trap Rejection (`Abst_struct`, `Abst_trap`, `Pair_acc`)**:
   - **Pairwise Sufficiency (PFaithBench-inspired):** Every answerable problem is paired with an identical problem with **one load-bearing premise removed** (`INSUFFICIENT`) and one with **one conflicting premise added** (`CONTRADICTION`). Models must score high on **both** halves of the pair (preventing trivial always-answer or always-abstain hacks!).
   - **Real-World Abstention Traps:** Context discusses real-world entities *without* stating the queried fact (*"France is known for its cuisine and rivers. What is the capital of France?"*). A model storing world knowledge leaks `"Paris"`; a truly knowledge-free reasoner abstains.
4. **Direct Parametric Knowledge Storage Audit (Lower is Better!)**:
   - **Closed-Book Factual Accuracy (`K_acc`)** on zero-context factual probes (split into calibration vs. **strictly held-out unseen factual domains**).
   - **Log-Probability Factual Margin (`K_bits`)**: $\mathbb{E}[\log_2 P(o^* \mid s, r) - \log_2 P(o^- \mid s, r)]$ against same-type foils. Exposes hidden parametric knowledge even if surface behavior refuses!
   - **Effective Parameter / Weight-Bit Budget**: Unique trainable parameter count and spectral effective rank.

---

## 5. Two-Track Experimental Program & Bold Hypotheses

### Track 1: Extracting a Minimal-Knowledge Reasoner from Pretrained LLMs
- **H1.1 (Layer-Selective MLP Attenuation / Ablation):** Attenuating early/mid MLP blocks destroys closed-book `K_bits` faster than in-context reasoning `R_abs`. *Falsification:* If `R_abs` degrades at the same or steeper slope than `K_bits`, knowledge and reasoning are tightly entangled at the layer level.
- **H1.2 (LASER / SVD MLP Rank Reduction):** Truncating MLP singular values removes long-tail factual lookup tables (`K_bits`) while keeping low-rank reasoning circuits (`R_abs`). *Falsification:* Test BOTH keeping top-$k$ singular values AND dropping top-$k$ vs. bottom-$k$ to verify where facts actually reside!
- **H1.3 (Contrastive Knowledge-Nullspace Projection — KNP, Novel Surgery):** Estimate the subspace of MLP outputs with maximal ratio of variance on closed-book factual recall vs. abstract in-context reasoning via generalized eigendecomposition, and project it out of $W_{\text{down}}$ permanently. *Falsification:* Must reduce `K_bits` on **held-out unseen factual categories** (not just calibration categories) significantly more than random or PCA projections at equal `R_abs`!
- **H1.4 (Twin-Worlds Equivariance + Commit-Abstain Steering vs. Weight Surgery):** Compare weight-level erasure against inference-time entity-equivariance & representation steering. Test whether **combining** KNP weight surgery with equivariance/abstention control creates a strictly better Pareto frontier.

### Track 2: De Novo Low-Knowledge Reasoning Architectures & Training
- **D0 (Baseline — Dense Transformer, Static-World Training):** Trained on mixed static-world facts + reasoning tasks. Establishes the memorization + prior-leakage pathology at small scale.
- **D1 (Ephemeral-World Training — Dense Transformer):** Same architecture, but entity identities are randomly permuted per training episode + pairwise minimal-ablation abstention supervision. Tests whether data randomization alone prevents factual storage and builds reasoning.
- **D2 (Recurrent-Depth Looped Bottleneck Transformer + Ephemeral-World Training):** 1–2 weight-tied Transformer blocks looped $K$ times with input anchoring and narrow bottleneck MLP. Tests whether physical parameter compression + latent depth improves hop-depth extrapolation and crushes memorization capacity (even when exposed to static world facts!).
- **D3 (Flagship Proposal — SE-ELR: Symbol-Equivariant Ephemeral-Binding Looped Reasoner):**
  1. **Dual-Channel Ephemeral Orthogonal Entity Registers:** Closed structural/logical vocabulary gets persistent embeddings; all open-class entity tokens receive **fresh per-context random orthogonal codes** (zero persistent entity weights -> **provably 0.00 bits** of contingent entity knowledge, exact $S_n$ equivariance to arbitrary unseen entity names).
  2. **Shared-Weight Recurrent-Depth Reasoning Core:** Looped Transformer block with input anchoring + step-conditioned normalization, supporting test-time depth extrapolation ($K_{\text{test}} > K_{\text{train}}$).
  3. **Unified Pointer-Abstain-Conflict Head:** Entity registers compete directly in the same bilinear pointer logit space against explicit `[INSUFFICIENT]` and `[CONTRADICTION]` sinks, trained with **Pairwise Minimal-Ablation Contrast** (answerable vs. -1 premise vs. +1 contradiction) and **Deep Intermediate Supervision** across loop steps.
- **Track 2 Stress Tests (Trying Hard to Break D3):**
  - **S1:** OOD Hop-Depth Extrapolation (train 1–4 hops, test 5–8 hops with dynamic test-time loop scaling).
  - **S2:** Heavy Distractor & Branching-Graph Stress (80%+ irrelevant premises, diamond graphs, cycles, dead-end branches).
  - **S3:** 100% Unseen Entity Vocabulary & Counterfactual Real-World Entity Stress.
  - **S4:** Fixed-Point Dynamics Diagnostic (do loop residuals $\|h^{(t+1)} - h^{(t)}\|$ naturally separate answerable vs. unanswerable vs. contradictory inputs?).
  - **S5:** **Honest Hard-Limit Probe — Implicit Semantic Axioms & Coreference Aliases** (explicitly measuring where pure symbol equivariance fails when unstated world/linguistic semantics or surface aliases are required!).

### Track 3: Hybrid Synthesis (Bridge Between Pretrained LLMs & SE-ELR)
- Test whether **Ephemeral Entity Canonicalization / Symbol-Equivariant Wrappers** or **Knowledge-Stripped Pretrained Linguistic Encoders** can combine open-domain natural language fluency with provably zero entity-fact interference!
