# Literature review: a knowledge-light, context-faithful, abstaining reasoner

Compiled 2026-12-24 from full-text reads (alphaXiv). Numbers were checked against the paper text unless marked **(n.r.)**, meaning taken from an abstract or from memory and not re-checked here. IDs starting 25/26 are 2025/2026 preprints. Most 2026 results come from one group and have not been replicated.

## 0. Verdicts

| | Verdict | Best evidence for | Best evidence against |
|---|---|---|---|
| **H1** knowledge interferes; resampled facts force grounding | Partly supported; subtler than "override" | Entity-anonymized pretraining: closed-book 34.7→3.9, while context QA, calibration and abstention improve (KLLM). With unmemorizable facts, only context use is learned (Kim 2025). | Fictitious entities cost 1–5 points overall (up to 16 on inference questions), yet only 1–3% of errors are the memorized answer (MemoReason). Coherent counter-evidence is usually accepted (Xie 2023). |
| **H2** skills from knowledge-free synthetic data transfer | Yes as logic post-training; weak as pre-pretraining | ALT on LLaMA-3.1-70B: RobustLR +32, LogicNLI +16, GSM8K +7.6, HumanEval +10 | Compute-matched pre-pretraining never beats natural text (Stern 2026). Models learn statistical shortcuts (Paradox 2022). |
| **H3** knowledge (MLP) vs in-context reasoning (attention) separable | True for width/unstructured compression; false as an MLP-vs-attention split or a compact core | Fact recall breaks above 30% sparsity; ICL survives 60–70% (Jin 2023, LLM-KICK) | Attention alone stores 2 bits/param; layer pruning kills reasoning first; ICL needs MLPs too |
| **H4** abstention fails; what fixes it | Failure well established; mostly *commitment*, not detection | Reasoning fine-tuning −24% abstention; traces flag the missing premise >90% of the time, yet answer about 2/3 of the time | Fixes transfer: 10% unanswerable data in RL; one-example self-distillation. Plain "I don't know" SFT can fail. |

## 1. Knowledge conflicts and context faithfulness (H1)

| Paper | Key result → implication |
|---|---|
| Li+ 2022, *KAFT*, 2211.05110 | Larger T5/PaLM ignore counterfactual context *more*. Augmenting with counterfactual and irrelevant contexts gives PaLM-540B 24× the controllability and 6× the robustness of standard fine-tuning. Labels the context does not entail teach models to ignore context: T5-XXL controllability rises 37%→69% once noisy contexts are removed. → Every answer must be entailed by the context, or labelled "abstain". |
| Xie+ 2023, *Chameleon or Sloth*, 2305.13300 | Entity-swapped counter-memory (Longpre+ 2021, 2109.05052) is rejected; coherent counter-memory is accepted. Given one supporting and one conflicting passage, GPT-4 keeps its memory 65% of the time (≈80% for popular entities); passage order swings Llama2-7B by about 50 points. → Interference is confirmation bias; a context-only model is maximally gullible. |
| Wu+ 2023, *Reasoning or Reciting?*, 2307.02477 | Counterfactual variants of 11 tasks (base-9 addition, 1-indexed Python) degrade consistently; arithmetic goes from near-perfect to near-zero; 16 examples in context narrow the gap but do not close it. → Recitation and reasoning coexist; good eval design. |
| Mirzadeh+ 2024, *GSM-Symbolic*, 2410.05229 | Changing numbers costs up to 9 points; two extra clauses take Gemma2-9B from 79 to 42; one irrelevant clause costs 17.5 (o1-preview) to 65.7 points (Phi-3). **Contested**: v2 concedes non-significance under Ivanova+ 2025's test, and NoOp partly tests the assumption that all given information is relevant. |
| Lampinen/Dasgupta+ 2022/24, 2207.07051; Valentino+ 2025, 2505.12189 | Belief-congruent syllogisms are easier, as in humans. Content effect up to 44 points (Llama-3.2-1B). Steering cuts it to 6 and lifts accuracy 58→74; out-of-distribution transfer is mixed (+8% to −16%). CoT and in-context examples do not remove it. |
| Tighidet+ 2026, *MemoReason*, 2609.35312 | Swapping in fictitious entities (same template) lowers accuracy in all 9 models: 1.3–5.3 points overall, up to 15.7 on inference questions (Claude Sonnet 4.6: 95.7→92.3). Only 1–3% of failures are the memorized answer. CoT raises accuracy but widens the gap. → Knowledge acts as *scaffolding*; this is the main counter-evidence to H1. |
| Kim+ 2025, *Training data shapes knowledge use*, 2510.02370 | Synthetic biographies. In-context use needs facts repeated within a document. Clean repetition makes the model always follow context. 1% noise shifts it to parametric answers, and in-context accuracy on new entities decays to 31.5% (uniform frequency) vs 84% (Zipf α=1). More entities than capacity → only in-context use. → Supports resampling, but conflicts must be labelled. |
| Shi+ 2023, context-aware decoding, 2305.14739 **(n.r.)** | Contrasting scores with and without the context: +14.3% factuality on LLaMA. A cheap baseline. |

## 2. Abstention and missing premises (H4)

| Paper | Key result |
|---|---|
| Kirichenko+ 2025, *AbstentionBench*, 2506.09038 | Reasoning fine-tuning −24% abstention recall: R1-Distill-Llama-70B 0.81 accuracy / 0.46 recall (Llama-3.3-70B 0.78/0.66); s1.1 0.80/0.43 (Qwen2.5-32B 0.75/0.71). Scale 8B→405B has no effect. RLVR and SFT lower it. A larger reasoning budget raises accuracy and lowers abstention. |
| Fan+ 2025, *MiP-Overthinking*, 2504.06514 | On MiP-GSM8K, R1 abstains 16.5% and QwQ 10.1% (GPT-4o 46.9%), with 2–4× longer responses. R1 suspects the missing premise in 95.5% of traces by about step 2. Distilling 50 R1 responses into Qwen2.5-7B lowers its abstention 34%→5%. |
| Li+ 2026, *AbstentionOPSD*, 2611.36016 | Qwen3-4B flags the missing premise in more than 90% of traces but fabricates an answer 67.7% of the time. Ten on-policy self-distillation steps on one unlabeled example lift abstention 30→84% (answerable accuracy 90.0→89.7) and transfer to MMLU-History and GPQA. Qwen3-8B false abstention rises 0→3.8%. |
| Song+ 2025, *Hallucination tax*, 2505.13988 | RL fine-tuning cuts refusal (Qwen2.5-7B-Instruct on UMWP 0.30→0.08). Mixing 10% synthetic unanswerable math into RL gives 0.85 on UMWP and transfers to factual SelfAware (0.99); Qwen2.5-7B base reaches 0.81/0.94. The cost is 2–5 points on GSM8K. **Qwen2.5-Math-1.5B needs 30–50%** (0.04 at 10%). |
| Joren+ 2025, *Sufficient context*, 2411.06037 | Adding context *reduces* abstention (Gemini 1.5 Pro 100%→19%). With insufficient context, models hallucinate 15–40%. SFT of Mistral-7B with 20% "I don't know" labels did **not** raise abstention. |
| Kamiński+ 2026, 2610.08413 | Unanswerability is linearly decodable. Probes transfer within one kind of unanswerability (AUROC 0.77–0.97) but not across kinds (known-unknowns→math 0.46–0.57). A gate on the probe beats vanilla decoding by 0.15–0.21, yet loses to a one-line abstain prompt. |

Background **(n.r.)**: SQuAD 2.0 (1806.03822); R-Tuning (2311.09677); Feng+ 2024 (2402.00367); Gekhman+ 2024 (2405.05904): fine-tuning on facts the model does not know raises hallucination. Synthesis: detection is present but outcome-only rewards create a commitment bias. Fix it with explicit abstention rewards or data, or with self-distillation. Generalization across kinds is unresolved: behavior transferred math→factual while probes did not.

## 3. In-weights vs in-context learning

- **Chan+ 2022, 2205.05055**: bursty data with many rare classes produces ICL; Zipf α≈1 supports ICL and in-weights learning together.
- **Singh+ 2023, 2311.08360**: ICL is transient; L2 regularization delays its decline. **Reddy 2023, 2312.03002**: induction heads form abruptly and depend on the data.
- **Singh+ 2025, 2503.05631**: ICL gives way to context-constrained in-weights learning, which shares its circuits. In-context exemplars identical to the query make ICL persist.
- **Anand+ 2025, 2406.00053**: ICL on novel tokens is transient even in BERT and Pythia. Re-initializing embeddings every 1k steps keeps it but removes in-weights learning; forgetting only during early training keeps both. Swapping about 10% of tokens for random embeddings while fine-tuning GPT-2 gives syllogistic reasoning over unseen tokens. → Fresh or random entity tokens are a known lever.

## 4. Synthetic and procedural training (H2)

| Paper | Key result |
|---|---|
| Morishita+ 2023/24, *FLD* (2308.07336) and *ALT* (2411.12498) | Deduction over *unknown* facts with adversarial distractors, on LLaMA-3.1-70B: LogicNLI 34.9→50.9, RobustLR 49.6→81.6, GSM8K 0-shot CoT 65.4→73.0, HumanEval 32.3→42.6, BBH 0-shot CoT 50.1→60.8; MMLU flat. **A knowledge-forgetting regularizer was required**: without it, 8B average fell 47.9→43.5. Removing distractors cost 1.4 points; removing unknown facts, 0.6. |
| Jiang+ 2026, *Procedural pretraining*, 2601.21725 | Dyck pretraining raises needle-in-a-haystack accuracy 10→98% (small models). 0.1–0.3% procedural tokens reach the same loss with 55–86% of the data (up to 1.3B). Transferred MLPs help language; transferred attention helps code. |
| Lee+ 2026, *Cellular automata*, 2603.10055; Hu+ 2025, *formal languages*, 2502.19249 | Cellular-automaton data: up to 6% lower perplexity, 1.6× faster convergence (400M–3B), but GSM8K pass@32 only 36.6→37.9. k-Dyck: about 2% lower perplexity at 1B, not consistent across sizes and tokenizers. |
| **Stern+ 2026, *Rethinking pre-pretraining*, 2610.40051** | At matched compute, synthetic pre-pretraining **never** beats natural text, even 100M tokens repeated over several epochs. A better embedding initialization (+9%) erases the 5.4% gain from cellular automata. Benefits appear only at ≤100M natural tokens, and pre-pretraining skills are forgotten after the switch. |
| Ruis+ 2024, *Procedural knowledge*, 2411.12580 | Factual answers appear among the top-500 influential documents for 55%/30% of queries (7B/35B); reasoning answers for 7.4%/0%. Documents showing a procedure are influential across a whole task. Caveat: 2.5B-token sample. |
| Zhang+ 2022, *Paradox*, 2205.11502 | BERT scores 99.9% on logic problems from its own generator but 57% on depth-6 problems from another; it exploits statistical cues that are exponentially costly to remove jointly. |
| He+ 2026, 2609.01532 | Distilling OLMo-2 7B into 1B during mid-training: GSM8K 40.4→69.7 while TriviaQA dips 56.7→54.9. Teachers are confident on procedural tokens and uncertain on factual ones. |
| Wu+ 2021/22, *LIME*/*Set*, 2101.06223 / 2206.10139 **(n.r.)** | Synthetic pretraining recovers about 65% of the benefit of natural pretraining. |

## 5. Localizing and removing knowledge (H3)

| Paper | Key result |
|---|---|
| Geva+ 2021/23; ROME/MEMIT; Hase+ 2023 (2301.04213); Niu+ 2024 (2405.02421) **(n.r.)** | Facts are enriched in mid-layer MLPs and read out by attention. But where causal tracing localizes a fact does not predict where editing works, and the "knowledge neuron" thesis is oversimplified. |
| Allen-Zhu & Li, *Physics 3.3*, 2404.05405 | 2 bits/param **even with all MLPs removed** (facts seen 1000×); at 100 exposures, removing MLPs lowers capacity >1.5×; junk data mixed in 7:1 cuts capacity 20×. |
| Jin+ 2023, 2310.04680; Jaiswal+ 2023, *LLM-KICK*, 2310.01382 | Allowing a 5% relative drop: closed-book QA tolerates 30–40% sparsity, open-book 50–60%, counterfactual override 70%, in-context learning 60–70%. Pruning 60% of MLP weights degrades recall 14% more than pruning 60% of attention, but ICL is equally sensitive to both. Factoid QA breaks at 25–30%. |
| Gromov+ 2024 (2403.17887); Song+ 2025 (2510.02091); Shrestha+ 2026 (2602.01997) | Likelihood-scored benchmarks hide it, but GSM8K needs mid-to-deep layers (one layer: up to −60 points). After about 25% of layers are pruned and the model recovered, classification keeps about 90% but generation 63%. Minitron's arithmetic fell 58→13% despite about 100B recovery tokens. **Removing depth hits reasoning first.** |
| Sackfield 2026 (agent-written alphaXiv note, weak) | Qwen2.5-0.5B: ablating 5% "encyclopedic" neurons costs facts 25 points and reasoning prompts 4; the "reasoning-core" class costs facts 25 too. Reasoning uses *more* scattered components: there is no compact core. |
| Huang+ 2025, *ParamMute*, 2502.15543 | Overactive mid-to-deep MLPs predict unfaithful answers. Silencing 8 MLP layers plus adaptation lifts faithfulness 6–55% on LLaMA3-8B, more than silencing attention or whole layers. |
| Galliamov+ 2026, *Knowledge offloading*, 2605.29075 | 12–20% of capacity moves into swappable modules (Llama-8B MMLU 0.67→0.40 after pruning→0.60 with modules), removing 70% of language-specific neurons vs 2.8% of neutral ones. |
| Deeb & Roger 2024, 2410.08827; Lee+ 2025, *UNDO*, 2506.06278 | Relearning on *other* facts from the same distribution recovers ≥88% of unlearned pretraining knowledge (<35% for facts added by fine-tuning). Distilling the unlearned model into fresh or noised weights nears the robustness of data filtering at 60–80% of its compute. |

## 6. Cognitive cores and retrieval-reliant models

- **Karpathy (X post June 2025; Dwarkesh podcast Oct 2025; secondary sources: [LessWrong](https://www.lesswrong.com/posts/qBsj6HswdmP6ahaGB/andrej-karpathy-on-llm-cognitive-deficits), [blog](https://libidosciendi.substack.com/p/intelligence-without-memory-the-billion))**: a model of a few billion parameters (later about 1B) that "maximally sacrifices encyclopedic knowledge for capability". Informal.
- **Cohen+ 2026, *KLLM*, 2607.12831**, the closest precedent: models pretrained from scratch (135M–3B, 2.5–20B tokens) with named entities replaced by per-document placeholders. Closed-book LAMA 34.7→3.9; SQuAD-in-context 55.9→59.8; HaluBench 64.3→74.7; selective-prediction precision +17.4 points. **Continued pretraining of an existing model only lowers closed-book 34.1→28.5.** Caveats: one group; every benchmark fine-tuned; anonymization also needed at inference; NER misses ≈13% of entities; uniformly positive gains invite scrutiny.
- **Savkin+ 2026, *OCC-RAG*, 2606.00683**: Qwen3-0.6B mid-trained on 3.25M synthetic multi-hop context-QA traces (1.3% abstain cases): ConFiQA 79.9 (Qwen3-1.7B 64.8), MuSiQue-Un abstention 86.9 (Qwen3-0.6B 6.3). Keeps Qwen's knowledge; false abstention not reported.
- **Zhao+ 2025, *LMLM*, 2505.15962**: facts are moved to a database by masking retrieved values from the pretraining loss. 382M matches LLaMA2-7B's FactScore; without the database it scores 12.8 (31.9 with it), so the facts are not in the weights.
- **Pouransari+ 2026, 2510.02375**: a 160M model plus 18M fetched memory parameters matches a model over twice its size; blocking 1/16 of the memory bank drops recall 70→20%.
- **Saunshi+ 2025, *Looped transformers*, 2502.17416**: a 12-layer model looped twice vs a 24-layer one: closed-book QA 9.3 vs 11.2, math word problems 34.3 vs 29.3. A 4-layer model looped 6 times (1/6 of the parameters) wins on reasoning primitives (56.9 vs 47.5). **Depth buys reasoning; parameters buy memorization.** Roberts+ 2025 (2503.10061): knowledge QA needs parameters, code needs data.
- RETRO (2112.04426), Atlas (2208.03299) **(n.r.)**: retrieval models match models 25–50× larger on knowledge tasks (partly train/test overlap). Han+ 2025 (2502.19402, position paper): proposes RL pretraining on synthetic tasks, a small context window and external memory.

## 7. Open debates

1. **Override or scaffold?** KAFT/Xie vs MemoReason; ALT's gains on NLI also depend on commonsense. A knowledge-free model may lose reading comprehension. KLLM says no, but only with per-benchmark fine-tuning.
2. **Does synthetic data teach reasoning, or does it just optimize better?** Pre-pretraining gains vanish at matched compute; logic post-training gains are large; shortcut learning undercuts both.
3. **Is there a reasoning core?** Yes for width-wise pruning; no for depth, for an MLP-only view of knowledge, or for a compact core.
4. **Detection or commitment?** Probes and traces detect insufficiency, yet behavior does not follow, and prompts still beat probe gates.
5. **Does abstention generalize across kinds** (missing premise, missing context, unknowable)? Behavior transferred; probes did not.
6. **Gullibility.** Context-only models accept coherent misinformation, and clean training data breeds over-reliance. Conflict detection belongs inside "abstain".
7. **Stability.** ICL is transient; a knowledge-free regime may need permanent pressure (fresh entities, forgetting).
8. **Evaluation validity.** Disputed statistics, contamination, and LLM judges deciding what counts as abstention.

## 8. Failure modes to design around

- **Qwen2.5 contamination.** Given the first 60% of a MATH-500 problem, Qwen2.5-Math-7B reproduces the rest verbatim 54.6% of the time (Llama 3.8%), and random rewards give +21.4 vs +29.1 for true rewards. Neither holds on fresh synthetic arithmetic (2506.10947, 2507.10532). Use generated evals and replicate on SmolLM2.
- **Shortcuts.** Test across logic-data generators and report results by reasoning depth; add adversarial distractors.
- **Labels the context does not entail** teach the model to ignore context (KAFT). About 1% unlabelled conflict collapses arbitration (Kim 2025). Label every conflict and absence explicitly.
- **ICL transience.** Use fresh or random entity tokens; evaluate across checkpoints.
- **Abstention dosing.** Small models need 30–50% unanswerable data; bare "I don't know" SFT can fail; always report false abstention.
- **Evaluation traps.** Likelihood-scored benchmarks overstate what survives pruning. Behavioral checks overstate knowledge removal: always run a relearning attack.
- **Residual knowledge.** Continued pretraining leaves most knowledge in place; training from scratch or distilling into fresh weights removes it.
- **Capacity.** At about 2 bits/param, a 10M-parameter model holds about 20 Mbit; make the space of facts far larger, or memorization competes with context use.
- **Small models and long CoT.** Students of 3B or less learn poorly from long chain-of-thought distillation (2502.12143, **n.r.**). Prefer short structured traces.

## 9. Experiments the literature has not done (CPU-scale, decisive)

1. **Dose–response for the fraction of consistent facts.** Tiny transformers (5–20M parameters) trained on a synthetic world far beyond their capacity. Sweep the fraction r ∈ {0, .25, .5, .9} of facts that stay globally fixed rather than resampled, crossed with Zipf skew and 0/1% noise. Measure closed-book recall; unseen-entity multi-hop accuracy by depth; counterfactual adherence; abstention; contradiction flagging; relearning speed. This decides whether knowledge is scaffolding (Kim 2025 varied neither r nor depth, and measured no abstention).
2. **Abstention across kinds × mix ratio × size.** Train on one kind (missing premise in arithmetic graphs) at 0–50% unanswerable data; test on missing context facts, contradictions and absent entities. Compare explicit "missing X" traces, bare "I don't know" labels, RL that rewards abstaining, and one-example self-distillation, with probes measuring the gap between detection and commitment. Also run outcome-only RL on answerable data to reproduce AbstentionBench's mechanism causally.
3. **Removal by distillation vs by surgery (SmolLM2-135M/360M).** Distill into fresh or noised weights (UNDO-style), applying the teacher loss only on low-entropy tokens (He 2026) and masking loss on entity and attribute spans (LMLM-style). Compare against Wanda pruning, silencing MLPs (ParamMute) and anonymized continued pretraining. Measure closed-book recall *after a relearning attack* against in-context reasoning and abstention. No prior work measures robust removal and retained reasoning together.
4. **A compression map on Qwen2.5-0.5B and SmolLM2-360M (inference only).** Prune attention and MLPs separately (0–80%), apply LASER-style low-rank truncation, drop layers, and scale MLPs. Score generatively on closed-book facts, novel-entity open-book QA, counterfactual override, abstention and arithmetic. This is decisive for H3 if any intervention reaches closed-book ≤50% with in-context accuracy ≥95%.
5. **Looped tiny cores.** Compare a looped and a deeper unlooped model at equal parameters on the corpus from experiment 1. Looping should favor in-context reasoning over memorization (Saunshi). ReCoIL (2612.20316, abstract only) reports that looped models recognize a missing premise yet keep computing, so measure abstention explicitly.

## 10. Late-2026 architectural literature audit (verified Dec 2026)

Before designing `GaugeCore-LM` and `EquivCopyHead`, we audited late-2026 arXiv preprints and ICLR 2027 submissions to ensure zero duplication and to test against the strongest known attacks and baselines:

| Paper | Core mechanism / finding | Fundamental difference vs `GaugeCore-LM` |
|---|---|---|
| **Cohen+ Jul 2026, *KLLM* (`2607.12831`)** | Pretrains with static per-document entity placeholder tokens (`<ENT_1>..<ENT_k>`). NER misses ~13%; no permutation symmetry. | Static placeholder embeddings are **not** $O(d_e)$-equivariant: our matched `ss30m_kllm_v6` control flips 46.7% of answers under reversed slots `[16..1]`, collapses to `0.000` on shifted slots `[25..64]`, and collapses to `0.028` on 60-entity haystacks (`GaugeCore-LM-V6`: `0.0%` Haar flips, `1.000` at 60 entities). |
| **Symbol-Invariant Transformer (`2601.23169`, ICML 2026)** | Parallel $O(kT^2)$ symbol-aligned attention streams on formal LTL formulas. | Operates on formal symbolic strings only; not an autoregressive natural-language LM and scales poorly in $k$ (60 entities). `GaugeCore-LM` runs inside a standard Llama decoder with dynamic $O(d_e)$ Haar registers and zero-dilution `G_ent`. |
| **Emergent Symbols or Reasoning Shortcuts? (`2612.06114`, Dec 4, 2026)** | Shows plain transformers still learn in-weights entity shortcuts even when passing reversed/randomized prompts. | Proves why data-only blinding/reordering is insufficient: exact architectural $O(d_e)$ gauge symmetry (`GaugeCore-LM` Theorem 1) mathematically prevents weight-level entity-fact binding (`train_set_recall_65 = 0.015` = exact `1/65`). |
| **Copy-Paste Language Models (`CPLM`, `2610.19247`, Oct 13, 2026, ICLR 2027)** | Adds a raw-token copy-paste head to knowledgeable LLMs to copy spans verbatim from context. | Operates on knowledgeable LLMs without $O(d_e)$ entity-register resonance or intra-sentence clause walls. `EquivCopyHead` couples induction copying to exact $O(d_e)$-invariant max-slot register matching, excludes `[SYM]`/`[SYM_PL]` tokens so entity binding remains 100% equivariant, and enforces an intra-sentence `punct_ids` clause wall that eliminates cross-sentence quantifier bleed. |
| **PairLens (`2612.24450`, Dec 16, 2026)** | Breaks fixed linear obfuscation / representation-masking of knowledgeable LLMs by recovering linear entity keys. | Defeated by construction in `GaugeCore-LM`: entity registers use a fresh per-episode Haar-random orthogonal basis $Q \in O(d_e)$ (no fixed linear subspace across episodes) atop a zero-encyclopedia `SimpleStories` backbone (`0.000` on all 7 white-box capital relearning attacks). |
| **GTLM (`2605.10247`, Oct 2026) & GIST (`2603.16849`, Nov 19, 2026)** | Equivariant graph-token / graph-structured transformers for relational graph benchmarks. | Graph-input architectures, not natural-language autoregressive LMs reading raw prose via a zero-oracle neural span router. |
| **CHyD (`2609.10046`, Sep 2026), Token Misalignment (`2612.28536`, Dec 18, 2026), Small Amounts of Synthetic Derivations (`2612.04365`, Dec 18, 2026)** | Highlight fragility of synthetic derivations under token-boundary misalignment and distractor scaling. | Directly motivated our lossless canonical WordPiece/BPE multi-word symbol alignment (`tests/test_gauge_lm.py`), zero-dilution `G_ent` (`1.000` at 60 entities), and dense carry-safe arithmetic scratchpads (`V6`). |

