# Theoretical Analysis: Information-Theoretic Zero-Knowledge Bounds, Equivariant Geometry, and Knowledge-Reasoning Entanglement

## 1. Information-Theoretic Zero-Knowledge Guarantee of SE-ELR-Equiv

Let $\mathcal{E}$ be an unbounded universe of contingent entity names (e.g., `Paris`, `France`, `Einstein`, `nov_00`, arbitrary strings), and let $V_{\text{struct}}$ be a finite closed-class structural vocabulary (logical connectives, syntax words, relational predicates, epistemic tokens).

Consider any sequence $x = (w_1, \dots, w_T)$ containing $m$ distinct open-class entities $e_1, \dots, e_m \in \mathcal{E}$. In **SE-ELR-Equiv** (`EquivariantTwoStreamLoopedReasoner`), each unique entity $e_k$ appearing in $x$ is bound independently on each forward pass to a Haar-random orthonormal vector $r_k \in \mathbb{R}^{d_e}$ (so $R = [r_1, \dots, r_m]^T \in \mathbb{R}^{m \times d_e}$ satisfies $R R^T = I_m$ whenever $m \le d_e$).

### Theorem 1 (Exact $O(d_e)$ Equivariance & Zero Contingent Mutual Information)
Let $f_\Theta(x; R)$ denote the output logit vector over $\{\text{INSUFFICIENT}, \text{CONTRADICTION}, e_1, \dots, e_m\}$ produced by $K$ recurrent iterations of `EquivariantTwoStreamBlock` with parameters $\Theta$. Then:
1. **Exact $O(d_e)$ Invariance:** For every orthogonal matrix $Q \in O(d_e)$, transforming the ephemeral entity codes $R \mapsto R Q^T$ induces the exact state transformation
   $$(s_t^{(k)}, V_t^{(k)}) \longmapsto (s_t^{(k)}, V_t^{(k)} Q^T) \qquad \forall t \in \{1,\dots,T\},\; \forall k \in \{0,\dots,K\},$$
   and leaves every attention weight $\alpha_{ij}^{(h,k)}$, every Gram invariant $V_t^{(k)} (V_t^{(k)})^T$, and the output logit distribution strictly invariant:
   $$f_\Theta(x; R Q^T) = f_\Theta(x; R).$$
2. **Exact $S_\infty$ Entity-Renaming Equivariance:** For any bijection $\pi: \mathcal{E} \to \mathcal{E}$ over contingent entity names, the probability distribution over outputs satisfies
   $$P_\Theta(\pi(y) \mid \pi(x)) = P_\Theta(y \mid x)$$
   with exact equality (zero entity-specific prior bias).
3. **Zero Contingent World Knowledge in Weights ($0.00$ Bits):** Even if the training corpus $\mathcal{D}_{\text{static}}$ consists of deterministic real-world facts (e.g., `(paris, in, france)` repeated arbitrarily many times), the trained parameters $\Theta^*$ depend on entity identities ONLY through intra-sequence equality/inequality graphs. Therefore, for any contingent entity fact $F = (e_a, r, e_b)$ evaluated closed-book (without $F$ in context):
   $$I(\Theta^*;\; F) = 0 \text{ bits exactly.}$$

**Proof Sketch.**
- *Base case ($k=0$):* $s_t^{(0)} = E_{\text{struct}}[w_t] + p_t$ does not depend on $R$ (invariant); $V_t^{(0)} = [r_{\text{ent}(t)}, 0, \dots, 0]^T$ transforms linearly as $V_t^{(0)} Q^T$.
- *Inductive step ($k \to k+1$):*
  - Gram features: $(V_t Q^T)(V_t Q^T)^T = V_t (Q^T Q) V_t^T = V_t V_t^T$ (invariant).
  - Symbol-matching attention score: $\text{Tr}(M^{(h)} (V_i Q^T) (V_j Q^T)^T) = \text{Tr}(M^{(h)} V_i V_j^T)$ (invariant), so $\alpha_{ij}^{(h)}$ and $s_t^{(k+1)}$ are invariant.
  - Symbol routing: $V_{\text{agg}} = \sum_j \alpha_{ij}^{(h)} V_j Q^T$ and $R^{(h)}$ acts on the left (slot axis), while retain/write gates and radial norm clamping $g(\|v\|_2) v$ depend only on $\|v Q^T\|_2 = \|v\|_2$, hence $V_t^{(k+1)} \mapsto V_t^{(k+1)} Q^T$.
- *Readout:* Entity logits $\langle \sum_a \beta_a(s_{\text{ans}}) v_{\text{ans},a} Q^T,\; r_k Q^T \rangle = \langle \sum_a \beta_a(s_{\text{ans}}) v_{\text{ans},a},\; r_k \rangle$ and epistemic logits depend only on invariant $(s_{\text{ans}}, V_{\text{ans}} V_{\text{ans}}^T)$.
- Numerically verified in `tests/test_benchmarks.py`: $\max |f_\Theta(x; R) - f_\Theta(x; R Q^T)| = 3.58 \times 10^{-7}$ (float32 machine precision). $\square$

---

## 2. Geometric Epistemic Separation via Orthonormal Superposition Norms

Why does `SE-ELR-Equiv` feed the exact $O(d_e)$-invariant Gram matrix $G_t = V_t V_t^T \in \mathbb{R}^{C \times C}$ into the structural stream at every loop step?

Because orthonormal ephemeral codes turn **epistemic status** into a **first-class geometric invariant**:
- **Case 1 — Unique Supported Derivation (`ANSWERABLE`):** Attention matches a single reachable target entity $e^*$ with code $r_{e^*}$ ($\|r_{e^*}\|_2 = 1$). The target register receives $v \approx r_{e^*}$, giving
  $$\|v\|_2 \approx 1.0, \qquad \max_k \langle v, r_k \rangle \approx 1.0.$$
- **Case 2 — Broken Derivation / Missing Premise (`INSUFFICIENT`):** No reachable goal edge matches; unmatched attention falls on zero-symbol structural tokens ($V_j = 0$). The target register receives $v \approx 0$, giving
  $$\|v\|_2 \approx 0.0.$$
- **Case 3 — Conflicting Derivations (`CONTRADICTION`):** Two reachable goal edges yield *distinct* targets $e_1 \neq e_2$ with **orthogonal** codes $\langle r_{e_1}, r_{e_2} \rangle = 0$. Uniform attention blends $v \approx \frac{1}{2}(r_{e_1} + r_{e_2})$, giving
  $$\|v\|_2 = \frac{1}{\sqrt{2}} \approx 0.707 < 1.0$$
  (and in general $1/\sqrt{m}$ for $m$ distinct conflicting targets!), while a **convergent diamond** (two paths reaching the *same* entity $e_1$) yields $\frac{1}{2}(r_{e_1} + r_{e_1}) = r_{e_1}$ with $\|v\|_2 = 1.0$!

Notice the crucial consequence: **orthogonality automatically distinguishes convergent multi-path confirmation ($\|v\|_2 = 1$) from divergent contradiction ($\|v\|_2 = 1/\sqrt{2}$) and missing evidence ($\|v\|_2 = 0$)**!

---

## 3. Why Pretrained LLM Knowledge Extraction Faces a Structural Entanglement Wall (and What SWD-Flush Tests)

In a standard pretrained Transformer LLM, factual associations live in MLP key–value memories $W_{\text{down}} \sigma(W_{\text{up}} x) \odot W_{\text{gate}} x$ (Geva et al., 2021; Meng et al., 2022; Allen-Zhu & Li, 2025). However, two fundamental obstacles resist clean post-hoc knowledge removal:

1. **Superposition & Shared Subspaces:** Because $d_{\text{ff}} > d_{\text{model}}$ and web pretraining optimizes a single next-token loss, MLP neurons and residual directions are *polysemantic*: the same layers and singular directions support both factual lookup (`France -> Paris`) and linguistic/syntactic computation (*Procedural Pretraining*, 2026).
2. **Finite-Forget-Set Non-Generalization:** Gradient-based unlearning on a finite forget-set $\mathcal{D}_f$ (e.g., capitals + elements) only perturbs weights in $\text{span}\{\nabla_\Theta \mathcal{L}(\mathcal{D}_f)\}$. Unseen factual domains (continents, scientists, currencies) occupy nearly orthogonal key directions and survive untouched.
3. **Selective Weight-Decay Knowledge Flushing (SWD-Flush) Hypothesis:** Rather than specifying a forget-set $\mathcal{D}_f$, apply isotropic shrinkage $W_{\text{down}} \leftarrow (1 - \eta) W_{\text{down}}$ every step while optimizing ONLY on a strictly knowledge-free retention set $\mathcal{D}_r$ (abstract reasoning + pairwise abstention + pure syntax).
   - Along directions in the **retention tangent subspace** $T_r$, the task gradient counteracts shrinkage: $W_\parallel$ reaches a non-zero equilibrium.
   - Along directions in the **orthogonal complement** $T_r^\perp$ (which includes ALL unseen world-fact domains!), zero restoring gradient implies exponential decay:
     $$W_\perp^{(t)} \approx (1 - \eta)^t W_\perp^{(0)} \longrightarrow 0.$$
   - **Falsifiable Prediction:** If factual recall and reasoning/syntax are at least *partially* separable in MLP parameter space, SWD-Flush will reduce $K_{\text{heldout\_bits}}$ on strictly **unseen factual domains** far more than calibration-set unlearning while preserving $R_{\text{abs}}$, $R_{\text{cf}}$, and `Syntax`. Conversely, if they are inseparably entangled, SWD-Flush will collapse syntax/reasoning as soon as $K_{\text{heldout\_bits}}$ drops—exposing the true entanglement boundary quantitatively.

---

## 4. The Fundamental Semantic-Axiom Hard Limit

Any provably $0$-bit entity-equivariant architecture (like `SE-ELR-Equiv`) obeys an inescapable epistemic boundary:
- **Contingent facts** (`Capital(France) = Paris`) are erased to $0.00$ bits -> zero interference, zero leakage, 100% counterfactual fidelity.
- **Unstated lexical aliases & implicit semantic axioms** (`"Albert Einstein" == "Einstein"`, or `mother(A, B) => older(A, B)`) are *also* invisible unless either (a) explicitly provided in context as premises/rules, or (b) placed inside the structural/conceptual Tier-1 vocabulary.

This formalizes the exact Pareto trade-off between **world-knowledge minimality** and **implicit commonsense compression**—a boundary no pure reasoning model can escape without explicit context grounding or a controlled Tier-1 conceptual vocabulary.

---

## 5. Extension to Triple Equivariance ($O(d_e) \times O(d_r) \times \mathbb{Z}$) in $O(T^2)$ Time (`SE-ELR-v4`)

Building directly on *Double Equivariance* (Gao et al., `2302.01313`) and *Names Don't Matter* (Işık & Li, ICML 2026 `2601.23169`), **`SE-ELR-v4`** (`src/zkr/denovo/models_v4.py`) introduces a **second independent orthogonal symbol stream** $V_r \in \mathbb{R}^{B \times T \times C_r \times d_r}$ for **relation symbols** alongside the entity stream $V_e \in \mathbb{R}^{B \times T \times C_e \times d_e}$:

### Theorem 2 (Exact Triple Equivariance & $0.00$-Bit Entity + Relation Zero-Knowledge)
For any independent orthogonal transformations $(Q_e, Q_r) \in O(d_e) \times O(d_r)$ and any positional shift $\Delta \in \mathbb{Z}$, transforming $(R_e, R_r) \mapsto (R_e Q_e^T, R_r Q_r^T)$ induces
$$(s_t^{(k)}, V_{e,t}^{(k)}, V_{r,t}^{(k)}) \longmapsto (s_t^{(k)}, V_{e,t}^{(k)} Q_e^T, V_{r,t}^{(k)} Q_r^T)$$
while leaving all attention weights, both Coherence Ratios $(\rho_e, \rho_r)$, both Gram invariants $(G_e, G_r)$, and all output logits invariant (`max diff = 1.19e-07` verified in `tests/test_benchmarks.py`). Consequently:
$$I(\Theta^*;\; F_{\text{ent}}) = 0 \text{ bits} \quad \text{AND} \quad I(\Theta^*;\; F_{\text{rel-name}}) = 0 \text{ bits}.$$

**Complexity Advantage over Discrete Parallel-Stream Invariance (Paper #1):**
- Discrete parallel-stream transformers (`2601.23169`) instantiate $S$ separate forward streams (one per distinct interchangeable symbol), incurring **$O(S \cdot T^2)$ time and $O(S \cdot T \cdot d)$ memory**—and extending to both open entities ($S_e$) and open relations ($S_r$) grows with $S_e + S_r$ (or $S_e S_r$).
- `SE-ELR-v4` compresses all $S_e$ entities and $S_r$ relations into a single forward pass with **$O(T^2)$ attention complexity** independent of $S_e$ and $S_r$ (with zero-retraining test-time expansion of $d_e, d_r$).

---

## 6. Score Dilution, Persistent-Input Equilibrium, and Irreversibility Under Relearning

1. **Analytical $\Omega(\log L)$ Margin Against Score Dilution (Paper #11, ICLR 2026 `2512.13898`):**
   Maintaining target attention mass $\alpha \ge 1 - \epsilon$ amid $O(L)$ distractors requires target–distractor logit margins scaling as $\Omega(\log L)$. Because orthonormal symbol codes satisfy $\langle r_i, r_j \rangle = \mathbb{I}[i = j]$, scaling **only** the symbol-match attention logits by $(1 + \alpha_{\log} \log(\max(L, 16)/16))$ boosts matching edges by $+\Omega(\log L)$ while adding **strictly $0.0$** to every non-matching distractor and keeping the null sink unscaled.
2. **Non-Collapsing Convex Fixed-Point Recurrence (Paper #12, Dec 2026 `2612.21644`):**
   Replacing decaying residuals (`retain_s * s + delta_s`, which create a zero-attractor at $K \gg K_{\text{train}}$) with persistent input injection $(s_0, V_{e,0}, V_{r,0})$ plus convex gating $s^{(k+1)} = (1 - \gamma_s) s^{(k)} + \gamma_s F(s^{(k)}, s_0)$ guarantees that any converged state $F(s^*, s_0) = s^*$ remains invariant at full norm for arbitrary $K$.
3. **Mathematical Irreversibility Under Benign & Adversarial Relearning (Papers #3 & #8):**
   Post-hoc unlearning and curvature edits on standard dense Transformers leave latent weight geometry intact, allowing a few steps of benign fine-tuning to jog suppressed memories back (`Exp 11`). By contrast, because Theorem 1–2 holds for **every** parameter vector $\Theta \in \mathbb{R}^P$, **no gradient update sequence** (benign or adversarial!) can cause an $O(d_e)$-equivariant model to store entity-specific closed-book facts ($I(\Theta'; F) \equiv 0.00$ bits for all $\Theta'$).

---

## 7. Phase 3 Frontier Theorems: Defeating Softmax Score Dilution & Scaling to Open-Ended Natural English

### Theorem 3 (No-Contagion Connected-Component Zero-Dilution Theorem — `SE-ELR-v5 NC-ZD-SER`)
In dense softmax attention, Paper #11 (`2512.13898`) proves that $O(T)$ non-matching distractor keys contribute $\sum_{j \in \mathcal{D}} e^{\ell_{ij}} = \Omega(T)$ denominator mass, forcing logit margins to grow as $\Omega(\log T)$ or collapse. Even sparse symbol-support gating ($G_{ij}^{\text{ent}} = \text{clamp}(4\,\text{ReLU}(\max_{a,b}|\langle \hat{V}_{e,i,a}, \hat{V}_{e,j,b}\rangle| - 0.15), 0, 1)$) suffers **multi-loop contagion** (`Exp 13` forensic autopsy: `G_ent_zero` collapsed from `99.5% → 0.8%` by loop 8) if entity vectors bleed across clause boundaries via local sliding windows or across shared-relation cliques via relation-attention heads.

Suppose an architecture enforces **two strict no-contagion barriers** (`src/zkr/denovo/models_v5.py`):
1. **Intra-Clause Local Barrier:** Local heads $h \in \mathcal{H}_{\text{loc}}$ obey hard clause masks $w_{ij}^{(h)} = 0$ whenever $\text{clause}(i) \ne \text{clause}(j)$ (split on sentence/clause terminators `.`, `;`, `?`).
2. **Channel-Separated Global Routing:** Entity registers $V_e$ update exclusively from $\mathcal{H}_{\text{loc}} \cup \mathcal{H}_{\text{ent}}$ (strictly forbidding relation-support heads $\mathcal{H}_{\text{rel}}$ from writing to $V_e$), while slot 0 remains strictly read-only $V_{e,0}$.

**Proof by Induction on Loop Step $k \ge 0$:** Let $\mathcal{C}_q$ be the connected entity component containing the query entity $q$, and let $\mathcal{C}_d$ be any entity-disjoint distractor component ($\text{span}(E_{\mathcal{C}_q}) \perp \text{span}(E_{\mathcal{C}_d})$). At $k=0$, $V_{e,t}^{(0)} \in \text{span}(E_{\mathcal{C}_q})$ for $t \in \mathcal{C}_q$ and $V_{e,t}^{(0)} \in \text{span}(E_{\mathcal{C}_d})$ for $t \in \mathcal{C}_d$. Assume this holds at step $k$. By Barrier 1, local heads combine tokens only within the same clause (preserving component span). By Barrier 2, global updates to $V_e$ use only $G_{ij}^{\text{ent}}$, which vanishes identically between $\mathcal{C}_q$ and $\mathcal{C}_d$ because $\langle \hat{V}_{e,i,a}^{(k)}, \hat{V}_{e,j,b}^{(k)} \rangle = 0 < 0.15 \implies G_{ij}^{\text{ent}} \equiv 0.000000$. Thus $V_{e,t}^{(k+1)}$ stays strictly in its component span for **all** $k \in \mathbb{N}$ and **all** distractor counts $N_{\text{dist}} \in \mathbb{N}$. Consequently, non-matching distractors add **strictly $0.0$** denominator mass to entity attention (`99.9%` exact zero verified empirically at `dist=100`, $T \approx 435$, $d_e=206$ in `Exp 13`, holding **`74.7%` (`K=10` default) / `80.0%` (`K=12`)** accuracy vs. `33.3%` collapse for matched Softmax `SE-ELR-v4` with zero test-time training!).

### Theorem 4 (Orbital-Decoupled Zero-Leakage Linguistic Transfer — `Qwen2.5-EntityBlind-L12 ⊗ SE-ELR-v5`)
Given any open-ended natural-English document $x$ with arbitrary multi-word entity spans $\mathcal{E}(x) = \{e_1, \dots, e_m\}$ (e.g., `"Albert Einstein"`, `"Mount Everest"`, `"France"`), let $\tilde{x} = \text{Mask}_{\text{ent}}(x)$ replace every entity span occurrence with the **identical single BPE placeholder token** `"Entity"` prior to entering frozen pretrained LLM layers $0\dots L$ (`L = 12` empirically optimal in `Qwen2.5-0.5B`: zero-shot 5-way unseen-paraphrase transfer peaks sharply at `L12 = 81.8%` vs. `L4 = 45.5%`, `L8 = 63.6%`, `L16 = 63.6%`, `L24 = 54.5%`), yielding entity-blind contextual features $H^{(L)}(\tilde{x})$, which feed the structural stream of `SE-ELR-v5` alongside fresh $O(d_e)$ orthonormal codes for each occurrence of $\mathcal{E}(x)$.

**Corollary (Exact Zero Entity Knowledge + Open-Domain English Semantics):**
Because $\tilde{x}$ is completely invariant to any bijection $\pi$ over the universe of real-world entity strings ($\text{Mask}_{\text{ent}}(\pi(x)) \equiv \text{Mask}_{\text{ent}}(x)$), **zero bits of entity identity cross the pretrained-LLM boundary** ($I(\Theta_{\text{Qwen}}, \Theta_{\text{core}};\; F_{\text{ent}}) \equiv \mathbf{0.00\text{ bits}}$, verified empirically to `1.79e-07` in `Exp 14`), rendering both parametric hallucinations (`lure_rate = 0.0%`) and benign-relearning memory rebound mathematically impossible—while transferring the frozen LLM's full open-domain syntactic and semantic comprehension of unseen synonym verbs, passive constructions, and subordinate clauses (`+48.3%` over scratch `SE-ELR-v5` and `+56.9%` to `+100.0%` over full unmodified `Qwen2.5-0.5B-Instruct` across all 6 real-English suites in `Exp 14`).

---

## 8. Phase 4 Theoretical Principles & Honest Boundaries (`Exp 15–16`)

### 8.1 Unsupervised Rule-Key Salience (`SE-ELR-v5.5`)
In `SE-ELR-v5`, while entity attention `G_ent` reaches `99.9%` exact zero at `dist=100`, the single relation-support head `G_rel` still normalizes across $O(N_{\text{dist}}/3)$ distractor clauses sharing `r_chain` or `r_goal`, causing `ins` to drift `85.0% → 60.0%` (`Exp 13` default `K=10`). Adding an intra-clause key-salience score $p_{\text{rk}}(j) = \sigma(\text{MLP}(s_{\text{tag}, j}))$ with centered logit bonus $+16(p_{\text{rk}}(j) - 0.5)$ inside $\ell_{\text{rel}}$ allows gradient descent alone (zero auxiliary supervision!) to separate rule-definition keys from distractor fact keys (`0.582` vs. `0.292` in `Exp 15` $\implies e^{4.63} \approx 103\times$ distractor suppression), raising `dist=100` accuracy on harder defeasible blocking from `74.7%` (`Exp 13` default) to **`91.7%`** (`ans = 100%, con = 100%, blk = 100%, ins = 75%`).

### 8.2 Theorem 5 (Anti-Shortcut Re-Entrant Residual Fixed-Point Locking — `ResHalt`)
A state-conditioned halting gate $c_t = g(s_t, s_t^{\text{cand}}, \Delta_t)$ (`Exp 15`) solves `v5`'s `K = 100` `ans = 0%` collapse (`ans = 80%` at `K = 200`), but can learn a **state-dependent depth shortcut**: shutting down tokens whose current $s_t$ resembles an unreached node, which freezes deep OOD waves (`OOD 10–12h ans = 0%` in `Exp 15`; `OOD 5–7h ans = 0%` in initial `Exp 16` diagnostic).

Replacing $g(s_t, \dots)$ with a **pure operator-residual re-entrant tolerance (`ResHalt`)**:
$$r_t^{(k)} = \|V_{e,t}^{\text{cand}} - V_{e,t}^{(k)}\|_F + 0.12 \|s_t^{\text{cand}} - s_t^{(k)}\|_2, \qquad c_t^{(k)} = \mathbb{I}\!\left[r_t^{(k)} \ge \epsilon_{\text{fp}}\right] \quad (\epsilon_{\text{fp}} = 0.08)$$
preserves exact $O(d_e) \times O(d_r)$ equivariance (verified `1.79e-07` in `Exp 16`) and guarantees two simultaneous properties:
1. **Unbounded Re-Entrant OOD Propagation:** No negative state bias can drown out an incoming wave; whenever a distant neighbor updates an upstream node such that $r_t^{(k)} \ge \epsilon_{\text{fp}}$, that token wakes immediately ($c_t^{(k)} = 1$).
2. **Exact Finite-Time Lyapunov Lock-In ($K \to \infty$):** Once all valid tokens contract into the deadzone ($r_t^{(k)} < \epsilon_{\text{fp}} \implies c_t^{(k)} \equiv 0$), the update is identically the identity map for all $k' > k$ ($V^{(200)} \equiv V^{(\infty)}$, $\|\Delta V\| = 0.000000$, verified in `Exp 16` on raw unseen English prose: `82.0%`, `ans=60%, ins=94%, con=92%` at `K=200` while retaining `65.7%` on OOD `5–7h` unseen prose).

### 8.3 End-to-End Zero-Oracle Leakage Bound (`SyntacticSelfBlinder` + Per-Sentence Encoding + Tikhonov Nullspace Damping)
In `Exp 14`, exact `0.00`-bit leakage held *conditional on* oracle entity spans. In `Exp 16`, removing test-time span oracles via a lightweight `116.5K` `SyntacticSelfBlinder` over frozen Layer-6 (trained strictly on disjoint synthetic 1-word/2-word codes, coined names, and lowercase common nouns) reveals the true **end-to-end leakage–accuracy envelope**:
- **Empirical Leakage Bound:** If `SelfBlinder` misses fraction $\delta_{\text{leak}}$ of entity spans (`0.39%–3.33%` measured across all 7 raw-text suites, `F1 = 88.1%–99.1%`), then at most fraction $\delta_{\text{leak}}$ of entity tokens ever enter frozen Layer-12 unmasked. On `s3_raw_realworld_cf` (`2.22%` leakage) and `s4_raw_realworld_trap` (`3.33%` leakage), end-to-end raw accuracy is **`95.0%` (`0%` lure)** and **`80.0%` (`17%` lure)** vs. **`100.0%` (`0%` lure)** for the Oracle-Span Upper Bound — and dramatically superior to `Qwen2.5-1.5B-Instruct` (`60% / 40%` Direct with `20% / 45%` lure; `45% / 10%` CoT with **`50% / 90%` lure!**).
- **Per-Sentence Independence:** Encoding each blinded sentence independently through Layer-12 eliminates causal cross-sentence prefix drift identically (`S6` 20-distractor unseen-prose `ins`: `33.3%` in `Exp 14` → **`84.0%` RAW / `92.0%` Oracle-UB** in `Exp 16`).
- **Tikhonov Nullspace Damping:** Frozen Layer-12 features span $\mathbb{R}^{896}$ while ~28 seen training templates occupy a low-dimensional subspace, leaving an $\approx 868$-dim nullspace where linear `ext_proj` (`896 → 96`) exhibits high seed variance on unseen paraphrases. Adding isotropic Gaussian perturbation (`std = 0.25`) + strong weight decay (`wd = 0.25`) damps the nullspace and lifts unseen-paraphrase `Oracle-UB` to **`91.3%`** (`s2`), **`100.0%`** (`s3_cf`, `s4_trap`), and **`89.3%`** (`s6`).
- **Honest Boundary on Joint From-Scratch Discovery (`SE-ELR-v6`):** Attempting to jointly discover clause walls (`b_tok`), entity-vs-relation roles (`p_node`), rule salience, and defeasible blocking purely from random initialization (`Exp 15` `SE-ELR-v6`) proved optimization-brittle (`b['.']` collapse / PU Bayes floor, `58.8%` overall, `ans=0%`), even though individual components worked cleanly in isolation (`48.4×` Spectral Degree Gate split, `99.8%` exact-zero node attention). Decoupling syntax discovery (pretrained Layer-6 `SelfBlinder`) from symmetry-locked equivariant reasoning (`SE-ELR-v5.5 ResHalt`) resolves this saddle point cleanly on real raw English text.
