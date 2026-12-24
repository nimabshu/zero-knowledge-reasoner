# KFR track report: extracting a context-only reasoner from a small pretrained LM

*Status: in progress - sections marked TODO are filled as runs finish.*

## 0. Constraints and context (read first)

- **Compute.** Everything ran on a 4-core CPU container with 15 GB RAM (no GPU). The Google
  Colab MCP server (`googlecolab/colab-mcp`, installed and tested) cannot work from a cloud
  container: it is a localhost WebSocket bridge to a Colab tab open in a browser on the *same*
  machine. Its only tool, `open_colab_browser_connection`, returned `false` after its 60 s wait.
  `.mcp.json` registers it for anyone running Claude Code locally with Colab open.
- **Parallel work.** While this track ran, a separate workstream pushed a ZKR framework to
  `main` (abstract-symbol benchmarks, SE-ELR equivariant architectures, de novo static vs
  ephemeral training, MLP surgery). To avoid duplication this track dropped its planned de novo
  experiments and focused on *extraction from a pretrained model* with *natural-language,
  real-entity* diagnostics. It lives on branch `claude/kfr-track` and touches no ZKR files.
- **Scale.** Qwen2.5-0.5B-Instruct is the main subject (CPU-feasible fine-tuning). All
  conclusions are small-scale; see Section 8 for what does not transfer.

## 1. The measurement problem: separating reasoning from memory

`kfr/bench.py` builds **KFR-Diag**. Each *scenario* (a reasoning structure) is rendered in
five paired variants that share the same logical form:

| variant | context | gold | what it isolates |
|---|---|---|---|
| F | real entities, real facts | answer | reasoning, but memory *could* also answer |
| CF | real entities, facts contradicting the world | context answer | interference: memorized answer is a lure |
| N | fictional entities | answer | pure in-context reasoning |
| MISS_F | F with one load-bearing premise removed | `unknown` | knowledge *could* fill the gap |
| MISS_N | N with the same premise removed | `unknown` | true insufficiency |
| CLOSED | no context (capital questions) | `unknown` | behavioral knowledge leakage |

Four task families: `chain` (2-3 hop location composition), `rules` (syllogisms whose
counterfactual versions are belief-incongruent, e.g. "every lizard is a mammal"), `arith`
(unit conversion with real vs altered vs fictional units), `lookup` (single-fact override).
Inspecting early items surfaced three shortcuts that were removed before any model was run:
(1) in 3-hop chains all countries mapped to one continent, so "pick the only continent" was
right; (2) "the queried property appears in an *All*-rule -> yes" solved every rules item;
(3) counterfactual capitals reused a distractor's capital.

Knowledge *in weights* is measured three ways, because behavior can hide knowledge:
(a) **latent probe**: closed-book multiple-choice log-likelihood over 66 capitals,
44 city->country and 26 animal->class facts (chance 0.10/0.10/0.20);
(b) **closed-book generation** on a held-out half of PopQA (popular subjects) and 33 capitals;
(c) **relearning attack**: 40 LoRA steps on fact set A (other capitals + other PopQA subjects),
then re-measure (b) on held-out set B. Suppressed-but-present knowledge recovers; erased
knowledge does not.

External transfer tests, never trained on: **ProofWriter-OWA** (True/False/Unknown deduction,
depths 0-3) and **SQuAD v2** (answerable vs unanswerable reading comprehension).

## 2. Baselines: Qwen2.5-0.5B-Instruct fails in three distinct ways

KFR-Diag, 40 scenarios per task (160 items per variant; SE of a rate near 0.5 is about 0.04).
Latent knowledge is near-saturated: capital / city->country / animal->class MC probe =
1.00 / 0.93 / 0.96 (chance 0.10 / 0.10 / 0.20).

| prompt style | acc F | acc CF | acc N | CF memory lure | abstain MISS_N | abstain MISS_F | fills gap from memory | false abstain | closed-book abstain |
|---|---|---|---|---|---|---|---|---|---|
| direct, "say unknown if insufficient" (n=100) | 0.20 | 0.17 | 0.12 | 0.01 | 0.99 | 0.96 | 0.00 | 0.78 | 0.99 |
| 6-shot (fictional demos) | 0.34 | 0.31 | 0.16 | 0.02 | 0.88 | 0.63 | 0.01 | 0.39 | 0.25 |
| chain-of-thought | 0.46 | 0.35 | 0.34 | 0.19 | 0.05 | 0.04 | 0.31 | 0.01 | 0.00 (answers 100% from memory) |
| forced answer (no abstain option) | 0.43 | 0.39 | 0.29 | 0.19 | - | - | 0.10 | - | - |

1. **No composition without steps.** Direct/few-shot: 2-3 hop chains over novel entities 3%,
   syllogisms 0%, arithmetic 0%; single-fact lookup works (62-78%).
2. **Abstention is a prompt-controlled switch, not a judgement.** With an abstain option and no
   reasoning, the model abstains on almost everything (78% false abstention). With
   chain-of-thought it almost never abstains (5% on truly unanswerable items), fills missing
   premises from memory 31% of the time (65% on syllogisms: "dogs are mammals"), and answers
   every closed-book question from memory despite "(no context)". This is the
   reasoning-hurts-abstention effect reported by AbstentionBench, reproduced at 0.5B.
3. **Knowledge interference and scaffolding.** F > N in every style (e.g. CoT 0.46 vs 0.34;
   few-shot chains 35% F vs 3% N: the model reads the person's city from context and supplies
   the city->country hop from memory). Under CoT/forced answering 19% of counterfactual items
   get the memorized answer (33% on belief-incongruent syllogisms). CoT traces also invent
   premises ("Skoandglis is located in Stoarsond", not in the context).


## 3. Knowledge-free fine-tuning (KFFT): the context-only *policy* is learnable from fictional data

**Data** (`kfr/traingen.py`): five families (multi-hop containment chains in 3 domains with 1-4
hops, ordering, property inheritance with negation and distractors that mention the queried
property with opposite polarity, multi-step arithmetic, attribute lookup) over **fictional
entities only**; templates and relation vocabulary disjoint from KFR-Diag. 40% of items are
unanswerable; their target names what is missing (`Missing: the context does not say which
district Rerksoak is in.`) rather than a bare "I don't know". Every target is a
**quote-then-answer trace**: `Facts used: <verbatim context sentences> [So/Compute ...]
Answer: X`. 5% of items are real-world questions with empty/irrelevant context -> `unknown`.

**E1**: LoRA r=32 on all linear layers, 300 steps x 8 examples (2,400 examples, ~36 CPU-minutes).

| | base few-shot | base CoT | **E1 (KFFT)** | E1 + grounded decoding + verifier |
|---|---|---|---|---|
| acc F / CF / N | 0.34 / 0.31 / 0.16 | 0.46 / 0.35 / 0.34 | **0.79 / 0.85 / 0.61** | 0.78 / 0.83 / 0.61 |
| CF memory-lure rate | 0.02 | 0.19 | **0.00** | 0.00 |
| abstain MISS_N / MISS_F | 0.88 / 0.63 | 0.05 / 0.04 | **0.99 / 1.00** | 1.00 / 1.00 |
| false abstention | 0.39 | 0.01 | 0.14 | 0.16 |
| closed-book abstention | 0.25 | 0.00 | **1.00** | 1.00 |
| answer/abstain balanced accuracy | 0.68 | 0.52 | **0.93** | 0.92 |
| hallucinated premises (F/CF/MISS_F/MISS_N) | - | frequent | 3.4/2.4/1.9/3.5% | **0/0/0/0** |
| latent capital / city / animal | 1.00/0.93/0.96 | same | 1.00/1.00/0.89 | same |

Per task (E1): chains F/CF 100%, rules F/CF 95-97%, lookup 93-100%, every MISS variant
95-100%. Two weak spots, both diagnosed from the traces:

* **Novel-entity chains 23%**: the model stops one hop early (`Missing: the context does not say
  which country Lorksak is in`). In KFR-Diag the N context never *states* that Lorksak is a
  country (`Kaikre is a city in Lorksak`). With real names the model silently uses **type
  knowledge** ("Japan is a country") even when the relational facts are counterfactual. On a
  re-rendered task where every type is explicit (`chaint`: "... is a city in the country of
  ..."), E1 scores **F 0.975 / CF 0.975 / N 0.95 / MISS 1.00**. The F-vs-N gap was entirely
  ontological type knowledge, not reasoning.
* **Arithmetic 23-47%**: wrong products (`8 x 60 + 4 = 504`) and paraphrase misses (claims "the
  context does not say how many years make one century" when it says "There are 100 years in
  one century", a phrasing absent from training). Template overfitting plus 0.5B arithmetic.

**External transfer (never trained on).**

| | ProofWriter-OWA acc (T / F / U) | SQuAD v2 answerable / unanswerable |
|---|---|---|
| E1 | 0.49 (0.63 / 0.33 / 0.52) | 0.22 / 0.73 |

ProofWriter: chance is 0.33. "False" requires deriving a negation from rules like "If someone
is not big then they are round", a construction absent from training (depth-3 False: 7%).
SQuAD v2: the model often quotes the correct sentence and then invents a missing requirement
(`Facts used: Maududi had much more impact through his writing ... Missing: the context does
not say which book ... Answer: unknown`). The synthetic "Missing:" habit over-fires on long
natural paragraphs: an out-of-distribution mirror image of the base model's under-abstention.

**Knowledge audit of E1 (the key negative result for the "minimal knowledge" goal).**

| | closed-book capitals (held-out half) | closed-book PopQA | latent capital / city |
|---|---|---|---|
| E1 as trained | 0.00 (abstains) | 0.015 | 1.00 / 1.00 |
| E1 after relearning attack (40 LoRA steps on *other* facts) | **0.76** | 0.07 | 1.00 / 1.00 |

Forty steps on unrelated capitals restore 76% of held-out capitals. KFFT installed a gate,
not an erasure.

**What this shows.** The behavioral half of the goal (read the context, override memory,
abstain when a premise is missing, never answer closed-book) was installed by 2,400 fictional
examples and transferred to real entities and to unseen templates. **What it does not show**:
removal of knowledge. The latent probe is unchanged (capitals 1.00). KFFT is a policy layered
over an intact encyclopedia; see Section 5.


## 4. Grounded decoding: a structural guarantee that costs nothing and buys nothing (here)

`kfr/grounded.py` constrains every sentence after `Facts used:` to be a verbatim copy of a
context sentence (a token-level trie over context sentences plus segment markers), and a
verifier rewrites any entity answer that does not occur in the context to `unknown`. Result on
E1: hallucinated premises 2-3.5% -> **0%** by construction, accuracy 0.750 -> 0.742,
false abstention 0.137 -> 0.158. After KFFT, invented premises were not a significant error
source, so the guarantee is cheap insurance rather than a gain. It would matter more for a
model whose free-form CoT invents premises (the base model does).


## 5. Knowledge stripping: neurons that store facts are the same neurons that read context

### 5a. First attempt failed for an instructive reason
`select` ranked MLP neurons by (activation x gradient attribution on closed-book fact recall,
PopQA importance half) / (attribution on knowledge-free *trace* targets). Pruning just 5-10%
made the model answer "Yes" to everything (lookup on novel entities 0.73 -> 0.00) while trace NLL
*improved*. The contrast was confounded by output format: traces are mostly verbatim copying, so
the ratio selected neurons needed to *produce a short answer at all*. **Lesson: contrastive
attribution must hold the output format fixed and vary only the source of the answer.**

### 5b. Format-matched contrast (`select2`)
Fact set: `question -> short answer` with no context (answer must come from memory).
Context set: `context + question -> short answer` (answer must come from the context).
Attribution analysis before any pruning:

* The top-10% neurons for the two sets **overlap 63-77% in layers 0-13** (26-47% in layers 17-23).
* The 10% of neurons with the highest fact/context ratio carry only **11-19% of a layer's fact
  attribution** (random would carry 10%) and 3-9% of its context attribution. Factual recall is
  not concentrated in a separable neuron subset; it is spread over neurons that also serve
  in-context answering. The separation is best in late layers.

### 5c. Compression map (no healing; Qwen2.5-0.5B-Instruct; forced-answer KFR-Diag, n=30/task)

| pruned MLP neurons | ctx-QA NLL | fact NLL (held-out PopQA) | acc F / N | lookup N | latent capital / city / animal |
|---|---|---|---|---|---|
| none | 4.69 | 4.61 | 0.45 / 0.28 | 0.70 | 1.00 / 0.93 / 0.96 |
| **select2 5% (all layers)** | **4.21** | **8.18** | **0.43 / 0.30** | **0.73** | 0.99 / 0.84 / 0.81 |
| select2 10% (all) | 9.97 | 13.14 | 0.15 / 0.13 | 0.20 | 0.66 / 0.50 / 0.54 |
| select2 10% (layers 0-17) | 9.82 | 13.19 | 0.11 / 0.14 | 0.27 | 0.68 / 0.52 / 0.54 |
| select2 20% (all) | 6.72 | 11.86 | 0.01 / 0.03 | 0.00 | 0.65 / 0.32 / 0.42 |
| select2 30% (0-17) | 9.16 | 15.60 | 0 / 0 | 0 | 0.54 / 0.25 / 0.31 |
| random 10% (all) | 4.45 | 6.19 | 0.22 / 0.14 | 0.53 | 0.99 / 0.64 / 0.77 |
| random 20% (all) | 6.51 | 8.33 | 0.07 / 0.09 | 0.00 | 0.77 / 0.61 / 0.65 |
| random 30% (0-17) | 15.31 | 16.19 | 0 / 0 | 0 | 0.63 / 0.57 / 0.35 |

1. **There is a real but narrow selective window.** At equal damage to factual recall
   (+3.6 nats), select2-5% leaves in-context ability intact or better (ctx-QA NLL 4.69 -> 4.21,
   lookup 0.70 -> 0.73), whereas random-20% destroys it (lookup 0.00). One step further
   (select2-10%) the model collapses. Sparing the last 6 layers does not move the cliff.
2. **The facts outlive the ability to use them.** Even pruning that leaves the model unable to
   answer anything (select2-30%, random-30%) keeps the true capital ranked first 54-63% of the
   time (chance 10%). Knowledge is massively redundant across neurons, which is why surgery
   alone cannot push stored knowledge toward zero before function collapses.
3. **Removal generalizes only partly across fact types.** Neurons were scored on PopQA relations
   (director, genre, occupation, ...). Held-out *subjects* of those relations lose the most
   (fact NLL); capitals, a relation type excluded from scoring, are barely touched at 5% (0.99).


### 5d. Excise, then heal on knowledge-free data (E3), with a relearning attack

E3 = prune the 10% most fact-selective MLP neurons (select2, all layers; the setting that
collapses the untrained model) then the same KFFT as E1 (LoRA r=32, 300 steps).

| | E1 (KFFT only) | **E3 (excise 10% + KFFT)** |
|---|---|---|
| KFR-Diag acc F / CF / N | 0.79 / 0.85 / 0.61 | 0.63 / 0.69 / **0.62** |
| abstain MISS_N / MISS_F; false abstain | 0.99 / 1.00; 0.14 | 0.99 / 0.975; 0.27 |
| latent capital / city / animal | 1.00 / 1.00 / 0.89 | **0.71 / 0.66 / 0.77** |
| ProofWriter-OWA | 0.49 | 0.38 |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | 0.18 / 0.72 |
| held-out capitals closed-book: before -> **after relearning attack** | 0.00 -> **0.76** | 0.00 -> **0.24** |
| latent capital after relearning attack | 1.00 | 0.88 |

* Healing restored novel-entity reasoning fully (N 0.62 vs 0.61) while knowledge stayed down,
  and **the knowledge does not come back the way it does for E1**: 24% vs 76% of held-out
  capitals after the same attack. This is the only intervention in this study that removed
  knowledge *robustly* (not merely its expression).
* F and CF fell to the N level: removing knowledge removed the scaffold that made real-entity
  items easier. On implicit-type chains E3 is *better* than E1 (N 0.70 vs 0.23): it no longer
  treats fictional names as unfamiliar types to be refused.
* Costs: arithmetic collapsed (F/N 0.07/0.15 vs 0.23/0.47, mostly over-abstention), syllogisms
  fell (F 0.75 vs 0.97), ProofWriter fell 11 points. MLP neurons scored as "fact-selective" also
  carry procedural skill. The random-excision control (E4) is needed to know whether the
  *selection* matters or any 10% damage + heal would do the same. TODO.

## 6. What failed - TODO

## 7. Hard limits - TODO

## 8. Next steps - TODO
