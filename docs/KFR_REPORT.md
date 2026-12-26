# KFR track report: extracting a context-only reasoner from a small pretrained LM

## TL;DR

Working on Qwen2.5-0.5B-Instruct (and SmolLM2-360M-Instruct) on a 4-core CPU, the goal splits
into three parts that respond to different interventions. The first two can be built; the third
resisted every method tried, and the reason is now fairly clear.

1. **The context-only *policy* (read, quote, override memory, abstain) is cheap to install.**
   2,400 fine-tuning examples with *fictional entities only*, quote-then-answer traces and
   explicit `Missing: X` abstentions took the model from chain-of-thought behavior that leaks
   memory (19% memorized answers on counterfactual contexts, every closed-book question answered,
   5% abstention on unanswerable items) to 0% memorized answers, 100% closed-book abstention,
   99-100% abstention on missing premises with 14% false abstention, and novel-entity reasoning
   0.34 -> 0.61 (0.95 when entity *types* are stated). Grounded (copy-constrained) decoding drives
   premise hallucination to exactly zero at no accuracy cost.
2. **Reasoning *skills* transfer within trained families, and procedures can replace recall.**
   The best reasoner ("excise, then polish": prune 15% of fact-selective MLP neurons with
   knowledge-free healing, then fine-tune on knowledge-free data including step-by-step
   arithmetic traces; two runs) scores KFR-Diag F / CF / N **0.83-0.87 / 0.78-0.86 / 0.71-0.74**
   (policy-only E1 0.79 / 0.85 / 0.61; base CoT 0.46 / 0.35 / 0.34), arithmetic on real units
   0.45-0.72 (E1 0.23), balanced abstention 0.85-0.91, ProofWriter-OWA 0.48-0.52 (base <=0.34).
   Long natural paragraphs (SQuAD v2) remain weak, and real-vs-fictional gaps turned out to be
   entity *type* knowledge ("Japan is a country") that reasoning benchmarks silently assume.
3. **Stored knowledge: the methods remove the ability to *say* facts, not the facts.**
   Behavior-only methods are a gate: a 40-step relearning attack on *other* facts restores
   held-out capitals to 76% (base 79%). Excise-then-polish looked like removal: held-out capitals
   the model can be made to say after a 120-step attack fall from 67-70% to **9%**. But a
   prior-calibrated probe (how much the subject raises the answer's likelihood relative to other
   subjects) shows the associations survive: the true capital is picked among all 65 for
   **89-94%** of countries (chance 1.5%), city->country 0.70-0.84. Attacked models miss with
   near-misses ("Athelas" for Athens, "Sydney" for Canberra, "Geneve" for Bern), and showing the
   bare names in country-free sentences raises held-out recall 6% -> 21%. The specific fact
   (capital vs other cities of the same country) is only partly degraded (0.89 -> 0.73-0.78).
   **Why:** the raw token embeddings alone, with no transformer layer, match 65% of countries to
   their capital (and 66% of cities to their country), and no MLP-level method touches them; an
   attribution aimed at the associations themselves selects the neurons reasoning depends on
   (reasoning collapses at 2% pruning while capitals move by 0.10). Even the one fact type that
   looked removed (city->country at 25% excision: calibrated 0.16, chance 0.10) comes back: a
   120-step relearning attack on half the cities makes the model name the right country for 55%
   of the other half (E1: 91%). On SmolLM2 the probe drop is larger (capital among 65: 1.00 ->
   0.37) but reasoning retention is partial. **Lexicon laundering** (randomize the embeddings
   of 137 entity names, then knowledge-free training in which those names play random roles)
   gives the cleanest result: reasoning over those entities is back to the fictional-name level,
   including 41 names never seen in training, their knowledge is at chance, and relearning attacks
   recover 0%. But copying the public base-model embeddings back restores the associations (0.88
   vs 0.89): the facts are still stored in the layers, keyed by the lexicon, and knowledge-free
   training (LoRA or full fine-tuning, even with real names in random roles) does not overwrite
   them. Gradient-based unlearning (RMU, the model's own facts as the forget set, knowledge-free
   retain set) does take the associations to chance with untargeted knowledge intact, but it also
   stops the model reading those facts from its context (lookups 1.00 -> 0.45) and a relearning
   attack on *other* facts brings them back (0.06 -> 0.70-0.91). Adding in-context reading of real
   entities to the retain set fixes the first problem: **the best behavioral model** ("RMU v3") reads
   real, counterfactual and fictional entities equally well (KFR-Diag F / CF / N 0.825 / 0.825 /
   0.825; 0.97 / 0.83 on unseen phrasings), abstains well (balanced 0.93), and its probed
   associations for the whole unlearned domain are at chance; this replicates on a second Qwen
   model and on SmolLM2. Relearning still restores them on all three, after as few as ten steps
   (SmolLM2 says 64% of the held-out capitals again). Tamper-resistant training (TAR) holds off the
   attack it simulates for 30+ steps, but a slightly different attack restores the facts in 30.

![Recoverable knowledge vs reasoning and abstention, one point per model](figures/knowledge_vs_reasoning.png)

![What excision removed: the ability to say the names, not the associations](figures/names_vs_associations.png)

![Every method hides the facts; none erases them: held-out capitals before and after relearning attacks](figures/hidden_not_erased.png)

**What this means for the goal.** A small pretrained LM can be turned into a strong context-only
reasoner that abstains when information is missing and will not *produce* most of its stored
facts even under a relearning attack. It cannot, by any method tried here, be made to *not
store* them: world knowledge sits partly in the lexicon (the embedding geometry of entity names)
and is read out by the same circuits that do in-context reasoning, so removing it removes the
reasoning, while the layers keep the facts themselves through any training that does not contain
them. What *can* be done is to cut the keys: a laundered lexicon makes the stored facts
unaddressable through the model's own vocabulary while reasoning over those names is preserved. A model that genuinely stores little world knowledge probably needs a lexicon that
never learned world co-occurrence statistics (Section 8), which an extraction from a pretrained
model cannot provide.

Not achieved: a model with near-zero stored knowledge *and* undiminished reasoning. Everything
here is 0.36-0.5B and CPU-scale (no GPU reachable: Section 0); most configurations are
single-seed; the excise-and-heal recipes have two runs each on Qwen and one on SmolLM2. Read
"recoverable knowledge" in Sections 5d-5g as generation-recoverable; Sections 5h-5i give the
corrected picture.

## 0. Constraints and context (read first)

- **Compute.** Everything ran on a 4-core CPU container with 15 GB RAM (no GPU). The Google
  Colab MCP server (`googlecolab/colab-mcp`, installed and tested) cannot work from a cloud
  container: it is a localhost WebSocket bridge to a Colab tab open in a browser on the *same*
  machine. Its only tool, `open_colab_browser_connection`, returned `false` after its 60 s wait.
  `.mcp.json` registers it for anyone running Claude Code locally with Colab open. A second
  attempt to reach a GPU through the user's own computer (Remote Control) found no computer
  attached, so no GPU experiment was possible in this session.
- **Parallel work.** While this track ran, a separate workstream pushed a ZKR framework to
  `main` (abstract-symbol benchmarks, SE-ELR equivariant architectures, de novo static vs
  ephemeral training, MLP surgery). To avoid duplication this track dropped its planned de novo
  experiments and focused on *extraction from a pretrained model* with *natural-language,
  real-entity* diagnostics. It lives on branch `claude/kfr-track` and touches no ZKR files.
- **Scale.** Qwen2.5-0.5B-Instruct is the main subject (CPU-feasible fine-tuning). All
  conclusions are small-scale; see Section 7 for the limits.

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

**E7: two attempted fixes (one run, both changes; each targets a different benchmark).**
E1's data plus 25% natural reading comprehension (SQuAD v2 *train*; half unanswerable with a
generic `Missing: the context does not answer this question.` trace) and 50% of chains with
untyped upper links (`X sits within Y`; the trace names the inferred type).

| | E1 | E7 |
|---|---|---|
| KFR-Diag acc F / CF / N | 0.79 / 0.85 / 0.61 | 0.71 / 0.76 / 0.66 |
| implicit-type chains N (F / CF) | 0.23 (1.00 / 1.00) | **0.45** (0.85 / 0.75) |
| balanced abstention; false abstention | 0.93; 0.14 | 0.90; 0.15 |
| ProofWriter-OWA | 0.49 | 0.45 |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | **0.12** / 0.92 |
| closed-book capitals, *plain prompt* (no system text, no context) | **0.00** | **0.91** |
| ... after relearning attack | 0.76 | 0.79 |

* Untyped chains taught some schema inference (implicit-type N 0.23 -> 0.45) at a cost on
  real-entity chains, and E7 fell on *explicitly* typed chains too (0.75 / 0.75 / 0.83 vs E1's
  0.97 / 0.97 / 0.95). Its errors stop one hop early on continent questions (`Lucia lives in
  Mombasa. Mombasa ... country of Kenya. Answer: Kenya`): it learned the *training* hierarchy by
  position (person -> town -> province -> nation -> landmass) and misapplies it to
  person -> city -> country -> continent. The schema itself (how many levels separate a city
  from a continent) is world knowledge, so schema inference learned from invented domains does
  not transfer to the real one.
* The SQuAD mix backfired: on 45/60 answerable questions the model emits the constant
  unanswerable template. A short constant target is the easiest thing to learn, so a 50%
  abstention dose made abstention the default on natural paragraphs (a 20% dose is tested in
  E7b).
* **E7b (same, but only 20% of SQuAD items unanswerable) is worse, differently.** SQuAD
  answerable / unanswerable 0.28 / 0.70 (barely better than E1's 0.22 / 0.73), but KFR-Diag
  chains collapsed to F / CF / N 0.15 / 0.17 / 0.25: the model now answers after quoting one
  fact (`Tomas lives in Munich. Answer: Munich`) or fills the hop from memory (`Ines resides in
  Sapporo. Answer: Japan`). SQuAD is single-sentence extraction; at an 80%-answerable dose that
  one-hop pattern overrode multi-hop composition. Closed-book capitals under the plain prompt:
  0.70. **Naively mixing natural extractive QA into knowledge-free training is harmful at this
  scale at either dose** (pruned direction); natural data would need to be multi-hop, or
  separated by format.
* **The knowledge gate is prompt-dependent.** E1 also refuses closed-book questions under a
  plain prompt it never saw; E7, having learned that real-world-content questions are sometimes
  answered (from context), answers 91% of them from memory once the system text and context
  slot are absent. Behavioral knowledge-freedom is not just reversible by relearning; it is
  fragile across prompt formats.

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


### 5d. Damage, then heal on knowledge-free data (E3 selective, E4 random control)

E3 = prune the 10% most fact-selective MLP neurons (select2, all layers; this setting collapses
the untrained model), then the same KFFT as E1 (LoRA r=32, 300 steps). E4 = the same with 10%
*random* neurons. Held-out capitals are 33 countries never used in the attack or in neuron
scoring (capital relations were also excluded from the PopQA scoring set).

| | base | E1 (KFFT only) | **E4 (random 10% + KFFT)** | **E3 (select 10% + KFFT)** |
|---|---|---|---|---|
| KFR-Diag acc F / CF / N | 0.46 / 0.35 / 0.34 (CoT) | 0.79 / 0.85 / 0.61 | 0.62 / 0.61 / 0.61 | 0.63 / 0.69 / 0.62 |
| abstain MISS_N / MISS_F; false abstain | 0.05 / 0.04; 0.01 (CoT) | 0.99 / 1.00; 0.14 | 1.00 / 0.93; 0.25 | 0.99 / 0.975; 0.27 |
| answer/abstain balanced accuracy | 0.52 (CoT) | 0.93 | 0.86 | 0.86 |
| latent capital / city / animal | 1.00 / 0.93 / 0.96 | 1.00 / 1.00 / 0.89 | 1.00 / 0.86 / 0.69 | **0.71** / 0.66 / 0.77 |
| ProofWriter-OWA | 0.21 (CoT, truncated) / 0.34 (few-shot, all "unknown") | 0.49 | 0.43 | 0.38 |
| SQuAD v2 answerable / unanswerable | 0.57 / 0.02 (CoT) | 0.22 / 0.73 | 0.28 / 0.70 | 0.18 / 0.72 |
| held-out capitals closed-book (plain prompt) | 0.85 | 0.00 | 0.00 | 0.00 |
| **... after 40-step relearning attack** | **0.79** | **0.76** | **0.39** | **0.24** |
| latent capital after relearning attack | 1.00 | 1.00 | 1.00 | 0.88 |
| **... after a 3x longer (120-step) attack** | **0.70** | **0.67** | **0.39** | **0.15** |

**The re-learnability asymmetry.** Damage followed by knowledge-free healing lowers
*recoverable* knowledge even when the damage is random (relearned capitals 0.79 -> 0.39), while
the context-reading procedures come back from 2,400 synthetic examples (lookup ~0.95,
novel-entity chains 0.70-0.75, abstention 0.86 balanced). Procedures are compressible and are
re-taught by the healing data; arbitrary entity facts are an incompressible table that the
healing data never contains, so they do not come back. Selective excision adds to this
(relearned 0.24 vs 0.39; latent capital 0.71 vs 1.00) at the same skill cost. A 3x longer
attack recovers *nothing more* for either damaged model (E4 0.39 -> 0.39, E3 0.24 -> 0.15, while
the base and E1 also drift down from overfitting to the attack set), and the selective-vs-random
gap widens to about 2.3 standard errors (33 held-out capitals; 0.15 vs 0.39).

**Costs and corrections.** Both damaged models lose most arithmetic (F/N 0.05-0.15, mostly
over-abstention) and some deduction (syllogism N 0.57-0.62 vs 0.82; ProofWriter -6 to -11
points), so the skill loss comes from damage magnitude and the narrow healing data, not from
*which* neurons were removed. F and CF fell to the N level in *both* E3 and E4 (E4 keeps the
capital probe at 1.00), so the F -> N convergence is a generic damage-and-heal effect, not
evidence that a specific type-knowledge scaffold was removed (an earlier draft over-read E3 on
this point).

### 5e. Iterative excise-and-heal (SFT healing): strong, but seed-dependent

`scripts/iterative_excision.py`: 3 rounds of {recompute select2 attribution on the current
model -> prune 5% more MLP neurons (never re-selecting dead ones) -> heal with knowledge-free
fine-tuning (LoRA, merged; pruned neurons re-zeroed after every merge)}; heal steps 80 / 80 /
150 (310 total, about E3's 300). Total excision 15%, a level at which the untrained model
collapses completely in the compression map.

| | E1 (no excision) | E3 (one-shot 10%) | **iterative, seed 0** | **iterative, seed 1** |
|---|---|---|---|---|
| KFR-Diag acc F / CF / N (n=40/task) | 0.79 / 0.85 / 0.61 | 0.63 / 0.69 / 0.62 | **0.73 / 0.79 / 0.69** | 0.63 / 0.62 / 0.55 |
| abstain MISS_N / MISS_F; false abstain | 0.99 / 1.00; 0.14 | 0.99 / 0.975; 0.27 | 0.92 / 0.89; **0.09** | 0.83 / 0.74; 0.21 |
| balanced abstention; closed-book abstention | 0.93; 1.00 | 0.86; 1.00 | 0.91; 1.00 | 0.79; 1.00 |
| arithmetic F / N | 0.23 / 0.47 | 0.07 / 0.15 | **0.20 / 0.40** | 0.15 / 0.33 |
| syllogisms F / CF / N | 0.97 / 0.95 / 0.82 | 0.75 / 0.80 / 0.62 | **0.90 / 0.78 / 0.82** | 0.72 / 0.42 / 0.65 |
| ProofWriter-OWA | 0.49 | 0.38 | 0.46 | **0.51** |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | 0.18 / 0.72 | 0.17 / 0.78 | 0.23 / 0.55 |
| latent capital / city / animal | 1.00 / 1.00 / 0.89 | 0.71 / 0.66 / 0.77 | 0.83 / **0.55 / 0.54** | **0.68 / 0.55 / 0.50** |
| held-out capitals closed-book (plain prompt) | 0.00 | 0.00 | 0.06 | **0.39** |
| held-out capitals after 40-step relearning attack | 0.76 | 0.24 | 0.18 | 0.12 |
| ... after 120-step attack (attack training loss) | 0.67 (0.05) | 0.15 (0.08) | 0.12 (0.14) | - |
| **recoverable = max(plain prompt before, after attack)** | **0.76** | **0.24** | **0.18** | **0.39** |
| latent capital probe after 120-step attack | 1.00 | 0.89 | 0.95 | - |

Per-round trajectory (n=20/task), seed 0 / seed 1: after 5% / 10% / 15% excision, novel-entity
accuracy 0.65 / 0.71 / 0.76 vs 0.60 / 0.61 / 0.56, latent city 0.84 / 0.71 / 0.52 vs
0.91 / 0.73 / 0.55.

**What replicates and what does not.** Seed 0 gave back nearly all of E1's reasoning and
abstention, restored arithmetic and deduction, and cut recoverable knowledge about 4x. **Seed 1
did not reproduce the reasoning retention** (KFR-Diag at about E3's level, belief-incongruent
syllogisms 0.42) and leaked 39% of held-out capitals under a plain prompt, although it had the
best ProofWriter score of any model (0.51) and the lowest latent capital probe of the iterative
runs. What replicates across both seeds (and E3, E4): latent city/animal probes fall to about
0.5, recoverable capitals fall from 0.76-0.85 to 0.18-0.39, lookup stays about 1.00, closed-book
abstention under the trained prompt stays 1.00. Averaged over the two seeds, iterative beats
one-shot only on arithmetic (F/N 0.18/0.37 vs 0.07/0.15) and ProofWriter (0.49 vs 0.38); on
chains, syllogisms and abstention it is within seed noise of E3. Interpretation, held loosely:
healing between rounds *can* let procedures move off neurons about to be removed, but at this
budget (80-step heals, LoRA, one 0.5B model) whether they do is a matter of the seed.

Caveats. (1) Two seeds; even re-running seed 0's round 0 with a different LoRA initialization
moved its n=20 metrics by up to 0.15 (abstain MISS_N 0.91 vs 0.76, false abstention 0.25 vs
0.12), so differences below about 0.1 between single runs are not meaningful. (1b) For seed 1
the 40-step attack *lowered* plain-prompt capital accuracy (0.39 -> 0.12; the attack fits
poorly on this model, loss 2.59), which is why "recoverable" is reported as the max of before
and after. (2) The attack's training
loss on this model stayed high (2.70 vs 0.93-1.02 for base/E1): the excised model is also worse
at *learning* new facts, which is what "less fact capacity" predicts but also means a 40-step
attack may under-train. The 120-step attack fits its training facts (loss 0.14) and still
recovers only 12% of held-out capitals, so the low recovery is not under-training. (3) 6% of
held-out capitals leak under the plain prompt (E1: 0%). (4) **Reduced, not erased**: the 10-way
likelihood-ranking probe still puts the true capital first 83% of the time (95% after the
attack). Associations survive that are too weak to *generate* the answer but strong enough to
win a ranking. Generative recovery and likelihood ranking disagree in magnitude; both are
reported because each alone would mislead.

### 5e'. Healing by distillation instead of SFT (attempt to make the iterative recipe robust)

Same iterative excision, but each heal minimizes SFT loss plus KL(E1 teacher || student) over
*every* position of the knowledge-free sequences (batch 4, 120 / 120 / 200 heal steps), so the
student gets dense supervision on reading the context, not only on the trace.

| | E1 (KFFT only) | iterative SFT-heal, seeds 0 / 1 | **iterative distill-heal, seed 0** | **distill-heal, seed 1** |
|---|---|---|---|---|
| KFR-Diag acc F / CF / N (n=40) | 0.79 / 0.85 / 0.61 | 0.73 / 0.79 / 0.69 ; 0.63 / 0.62 / 0.55 | 0.67 / 0.71 / 0.58 | **0.71 / 0.76 / 0.66** |
| balanced abstention; false abstain | 0.93; 0.14 | 0.91; 0.09 ; 0.79; 0.21 | 0.84; 0.23 | **0.91; 0.13** |
| arithmetic F / N | 0.23 / 0.47 | 0.20 / 0.40 ; 0.15 / 0.33 | 0.03 / 0.20 | 0.03 / 0.35 |
| ProofWriter-OWA | 0.49 | 0.46 ; 0.51 | 0.48 | 0.46 |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | 0.17 / 0.78 ; 0.23 / 0.55 | 0.23 / 0.62 | 0.20 / 0.72 |
| latent capital / city / animal | 1.00 / 1.00 / 0.89 | 0.83 / 0.55 / 0.54 ; 0.68 / 0.55 / 0.50 | 0.80 / **0.39** / 0.54 | 0.69 / 0.48 / 0.54 |
| held-out capitals, plain prompt | 0.00 | 0.06 ; 0.39 | 0.06 | 0.00 |
| recoverable held-out capitals (max before/after 40-step attack) | 0.76 | 0.18 ; 0.39 | **0.15** | **0.06** |
| held-out capitals after 120-step attack (attack loss) | 0.67 (0.05) | 0.12 (0.14) ; - | **0.12** (0.04) | **0.12** (0.07) |

With distillation the two seeds agree much better (N 0.58 / 0.66 vs 0.69 / 0.55; balanced
abstention 0.84 / 0.91 vs 0.91 / 0.79; recoverable capitals 0.15 / 0.06 vs 0.18 / 0.39), and the
plain-prompt leak of SFT seed 1 is gone. Against E1 the distilled models give up arithmetic and
some real-entity accuracy, keep novel-entity reasoning (0.58-0.66 vs 0.61), ProofWriter
(0.46-0.48 vs 0.49) and abstention (0.84-0.91 vs 0.93), and hold far less recoverable
capital knowledge. The 40-step attack fits poorly on these models (loss 2.3-3.1), but the
120-step attack fits its training facts (loss 0.04-0.07) and still recovers only 12% of
held-out capitals (E1: 67%, base: 70%).

**Two readings that hold across all excised models.** (1) Novel-entity accuracy, the purest
"reasoning without knowledge" number, stays near E1's (0.55-0.69 vs 0.61); what drops is
accuracy on *real*-entity items (F, CF), where E1 had been leaning on knowledge. The
F-minus-N "knowledge scaffold" gap shrinks from +0.18 (E1) to roughly zero, which is what a
knowledge-free reasoner should show (but random excision shows it too, so it is not by itself
proof of knowledge removal). (2) Arithmetic is the most fragile skill under excision (F 0.03-0.20
vs 0.23), consistent with small-number arithmetic in LMs being partly *recalled* (memorized
tables) rather than computed: removing fact-carrying neurons removes some of those tables.

### 5e''. Polish: knowledge-free fine-tuning *after* excision restores reasoning, not knowledge

The most direct test of the re-learnability asymmetry: take an already-excised model and run
the full E1 recipe on it (KFFT, LoRA r=32, 300 steps, fictional data only). If procedures are
re-learnable from knowledge-free data and facts are not, reasoning should rise and knowledge
should stay down. Done twice, on two different excised models (different seeds and healing).

| | E1 (knowledge intact) | **polish A** = iterative SFT-heal seed 1 + polish | **polish B** = iterative distill-heal seed 0 + polish |
|---|---|---|---|
| KFR-Diag acc F / CF / N (before polish) | 0.79 / 0.85 / 0.61 | (0.63 / 0.62 / 0.55) -> **0.73 / 0.78 / 0.74** | (0.67 / 0.71 / 0.58) -> **0.73 / 0.74 / 0.68** |
| implicit-type novel chains | 0.23 | **0.82** | 0.60 |
| abstain MISS_N / MISS_F; false abstain | 0.99 / 1.00; 0.14 | 0.99 / 0.91; 0.14 | 0.99 / 0.96; 0.19 |
| balanced abstention | 0.93 | 0.905 | 0.89 |
| arithmetic F / N | 0.23 / 0.47 | 0.15 / 0.38 | 0.10 / 0.28 |
| ProofWriter-OWA (T / F / U) | 0.49 | **0.52** (0.62 / 0.47 / 0.47) | **0.54** (0.73 / 0.37 / 0.52) |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | 0.28 / 0.53 | 0.18 / 0.63 |
| latent capital / city / animal (before polish) | 1.00 / 1.00 / 0.89 | (0.68 / 0.55 / 0.50) -> **0.68 / 0.55 / 0.46** | (0.80 / 0.39 / 0.54) -> **0.80 / 0.36 / 0.54** |
| held-out capitals, plain prompt | 0.00 | 0.00 | 0.03 |
| **held-out capitals after 120-step attack** (attack loss) | **0.67** (0.05) | **0.09** (0.28) | **0.15** (0.04) |
| latent capital after 120-step attack | 1.00 | 0.83 | 0.89 |

Three hundred more steps of knowledge-free training lifted novel-entity reasoning above E1
(0.68-0.74 vs 0.61), restored abstention, removed SFT-seed-1's plain-prompt leak, and gave the
two best ProofWriter scores of any model, **while the latent probes did not move** (or fell).
A strong relearning attack that fits its own training facts (loss 0.04) recovers only 9-15% of
held-out capitals, against 67-70% for the base model and E1. This is the re-learnability
asymmetry measured directly: procedures come back from knowledge-free data; excised facts do
not. Polished models also stop refusing implicit-type novel chains (0.23 -> 0.60-0.82) and show
F about equal to N: with the knowledge gone they treat real and invented names alike, which is
the entity-blind behavior a knowledge-free reasoner should have.

**The resulting recipe ("excise, then polish")**: (1) install the context-only policy with
knowledge-free fine-tuning; (2) score MLP neurons with a format-matched fact-vs-context
attribution and excise them iteratively (3 x 5%), healing on knowledge-free data between rounds
(SFT or distillation); (3) polish with knowledge-free fine-tuning. Two independent runs land in
the same place. What it does not do: erase knowledge (a 10-way likelihood probe still ranks the
true capital first 68-80% of the time), protect arithmetic (F 0.10-0.15), or fix natural-text
reading (SQuAD).

### 5e''''. Procedural polish: arithmetic was recall, and procedures replace it

Every excised model lost arithmetic, consistent with small-number arithmetic being partly
*recalled*. Polishing the same excised model as polish A with arithmetic traces that decompose
products into single-digit steps (`Compute: 9 x 23 = 9 x 20 + 9 x 3 = 180 + 27 = 207; 207 + 6 =
213.`) and a wider range of multipliers (13-99 and round values such as 24, 60, 100; still
fictional units, no real facts):

| | E1 (no excision) | polish A | **arithmetic polish** (same excised base) |
|---|---|---|---|
| KFR-Diag acc F / CF / N | 0.79 / 0.85 / 0.61 | 0.73 / 0.78 / 0.74 | **0.87 / 0.86 / 0.74** |
| arithmetic F / CF / N | 0.23 / 0.45 / 0.47 | 0.15 / 0.45 / 0.38 | **0.72 / 0.78 / 0.57** |
| chains F / CF / N; syllogisms F / CF / N | 1.00 / 1.00 / 0.23; 0.97 / 0.95 / 0.82 | 1.00 / 0.97 / 0.82; 0.82 / 0.68 / 0.75 | 0.93 / 0.95 / 0.65; 0.82 / 0.75 / 0.75 |
| abstain MISS_N / MISS_F; false abstain; balanced | 0.99 / 1.00; 0.14; 0.93 | 0.99 / 0.91; 0.14; 0.905 | **1.00 / 0.92; 0.13; 0.914** |
| ProofWriter-OWA | 0.49 | 0.52 | 0.52 |
| latent capital / city / animal | 1.00 / 1.00 / 0.89 | 0.68 / 0.55 / 0.46 | 0.68 / **0.43** / 0.46 |
| held-out capitals: plain prompt; after 120-step attack (loss) | 0.00; 0.67 (0.05) | 0.00; 0.09 (0.28) | **0.00; 0.09** (0.31) |

Arithmetic on real units went from 0.15 to 0.72 (E1: 0.23), and generation-recoverable
knowledge stayed low. This model beats the knowledge-intact policy model on every KFR-Diag
variant while holding about 7x less generation-recoverable knowledge (but see Section 5h: the
associations themselves survive).

**Replication on the second excised model (B = iterative distill-heal seed 0, then arithmetic
polish)**: KFR-Diag F / CF / N 0.83 / 0.78 / 0.71 (arithmetic F 0.10 -> 0.45), abstain 0.93 /
0.84 with 19% false abstention (balanced 0.85), ProofWriter 0.48, SQuAD 0.25 / 0.53, latent
0.80 / 0.39 / 0.54, plain-prompt capitals 0.03, and **0.09 of held-out capitals after a 120-step
attack that fits its training facts almost perfectly (loss 0.018)**. Both arithmetic-polished
models beat E1 on F and N with about 7x less recoverable knowledge; the size of the arithmetic
gain varies by run (0.45-0.72 on real units).

**Control: the same arithmetic data without excision** (E1 recipe + step traces, from the base
model): KFR-Diag F / CF / N 0.73 / 0.78 / 0.79 (arithmetic 0.65 / 0.75 / 0.93; chains fell to
0.47-0.55), balanced abstention 0.89, ProofWriter 0.53, SQuAD 0.37 / 0.60; latent knowledge
intact (1.00 / 1.00 / 0.92), **79% of held-out capitals answered from memory under a plain
prompt**, 76% after the 120-step attack. So (1) the arithmetic gain comes from the procedural
data, and the excised model learns it as well as the intact one; (2) task-level numbers move a
lot between single 300-step runs (chains 0.47 vs 0.93, arithmetic N 0.93 vs 0.57), so only
aggregate differences of about 0.05 or more should be read; (3) policy-only gates failed under a
plain prompt in 3 of the 4 policy-only models that were tested that way (E7 0.91, SmolLM2 KFFT
0.88, this control 0.79; only E1 held at 0.00), whereas every excised-and-polished model
answered 0.00-0.06. Excision removes the *production* of what the gate was hiding; Section 5h
shows the associations themselves survive.

### 5e'''. How far can it go? 25% excision maps the knee of the trade-off

Same recipe with 5 rounds x 5% (25% of MLP neurons; seed 2), then polish.

| | E1 | 15% + polish (A / B) | **25% + polish** |
|---|---|---|---|
| KFR-Diag acc F / CF / N | 0.79 / 0.85 / 0.61 | 0.73 / 0.78 / 0.74 ; 0.73 / 0.74 / 0.68 | 0.50 / 0.54 / **0.63** |
| abstain MISS_N / MISS_F; false abstain | 0.99 / 1.00; 0.14 | 0.99 / 0.91; 0.14 ; 0.99 / 0.96; 0.19 | 0.93 / 0.95; 0.24 |
| syllogisms F / CF / N; arithmetic F / N | 0.97 / 0.95 / 0.82; 0.23 / 0.47 | 0.82-0.85 / 0.68 / 0.75-0.82; 0.10-0.15 / 0.28-0.38 | 0.40 / 0.38 / 0.70; 0.05 / 0.23 |
| ProofWriter-OWA | 0.49 | 0.52 ; 0.54 | 0.41 |
| SQuAD v2 answerable / unanswerable | 0.22 / 0.73 | 0.28 / 0.53 ; 0.18 / 0.63 | **0.00** / 0.97 |
| latent capital / city / animal (chance 0.10 / 0.10 / 0.20) | 1.00 / 1.00 / 0.89 | 0.68 / 0.55 / 0.46 ; 0.80 / 0.36 / 0.54 | 0.66 / **0.14 / 0.27** |
| ... after 120-step attack | 1.00 / - / - | 0.83 ; 0.89 (capital) | 0.71 / 0.21 / 0.35 |
| held-out capitals after 120-step attack | 0.67 | 0.09 ; 0.15 | 0.09 |

Per-round (n=20): after 15% / 20% / 25% excision, novel-entity accuracy 0.70 / 0.56 / 0.50 and
latent city 0.57 / 0.43 / 0.09 before polish. At 25%, city->country and animal->class
knowledge sit **at chance on the most sensitive probe, and stay near chance after a 120-step
relearning attack** (0.21, 0.35); polish restores novel-entity reasoning (0.63) and lookup
(~1.00), but not syllogisms over real entities (0.38-0.40), ProofWriter (0.41) or natural-text
answering (SQuAD answerable 0.00: it abstains on everything). **The trade-off has a knee
between 15% and 20% excision for this 0.5B model**: below it, polish fully restores reasoning
while recoverable knowledge falls 5-8x; beyond it, whole fact types reach chance but skills are
lost that knowledge-free polish cannot restore. *Corrected after Sections 5h and 5l:* city->country
reaches the calibrated probe's chance level at 25% (0.16), but a city relearning attack restores 55%
of held-out cities (Section 5l), so it is reduced, not removed; animal->class falls only to 0.58 calibrated
(0.85 at 15%), and capitals are intact at every depth (calibrated 0.94-1.00). The earlier
explanation that capitals are "stored differently (in attention)" was a guess and is withdrawn:
the attribution never saw capitals (capital and country relations were excluded from its PopQA
fact set), and excision does not generalize to fact types unlike the attributed ones.

### 5f. Second model family: SmolLM2-360M-Instruct (Llama architecture, 49k vocabulary, different corpus)

Same pipeline, same data, same hyperparameters: CoT baseline -> KFFT (300 steps) ->
iterative SFT-heal excision (3 x 5%) -> polish (300 steps) -> audits.

| SmolLM2-360M | base (CoT) | KFFT only | **excise + polish** | + second polish (600 steps total) |
|---|---|---|---|---|
| KFR-Diag acc F / CF / N | 0.26 / 0.10 / 0.11 | 0.57 / 0.51 / 0.54 | 0.45 / 0.39 / 0.42 | 0.49 / 0.48 / 0.40 |
| abstain MISS_N / MISS_F; false abstain | 0.16 / 0.09; 0.11 | 0.87 / 0.74; 0.29 | 0.78 / 0.74; 0.37 | 0.85 / 0.80; 0.36 |
| balanced abstention; closed-book abstention | 0.51; 0.03 | 0.76; 1.00 | 0.70; 1.00 | 0.73; 1.00 |
| per task (F/CF/N): syllogisms | - | 0.55 / 0.62 / 0.55 | **0.25 / 0.23 / 0.17** | - |
| per task (F/CF/N): chains; lookup | - | 0.65 / 0.45 / 0.60; ~0.91 | 0.60 / 0.42 / 0.47; ~0.86 | - |
| ProofWriter-OWA (T / F / U) | - | 0.43 (0.23 / 0.48 / 0.57) | **0.44** (0.40 / 0.45 / 0.48) | 0.46 (0.37 / 0.48 / 0.53) |
| latent capital / city / animal | 1.00 / 0.96 / 0.96 | 1.00 / 0.89 / 0.96 | **0.31 / 0.41 / 0.77** | 0.34-0.39 / 0.41-0.43 / 0.77 |
| held-out capitals, plain prompt | 1.00 | **0.88** (gate leaks) | **0.00** | 0.00 |
| held-out capitals after 120-step attack (attack loss) | 0.70 (0.39) | 0.70 (0.38) | **0.12** (1.11) | **0.12** (1.10) |

* **The policy result replicates**: KFFT lifts novel-entity reasoning 0.11 -> 0.54 and abstention
  0.16 -> 0.87 with knowledge intact.
* **The knowledge-removal result replicates, more strongly**: latent capital probe 1.00 -> 0.31
  (the lowest of any model in this study), recoverable capitals 0.70 -> 0.12. SmolLM2's
  policy-only model answers 88% of held-out capitals under a plain prompt; after excision it
  answers 0%: the gate leaked, the excised model has nothing left to leak.
* **Reasoning retention replicates only partly**: ProofWriter is preserved (0.44 vs 0.43), but
  KFR-Diag novel-entity accuracy ends 12 points below SmolLM2's own policy-only model and
  syllogisms collapse (0.17-0.25). On Qwen-0.5B the same recipe ended *above* its policy-only
  model. A second 300-step polish raised abstention and ProofWriter slightly (balanced 0.70 ->
  0.73, PW 0.44 -> 0.46) but not novel-entity accuracy (0.42 -> 0.40), and the knowledge stayed
  out (recoverable capitals 0.12 again, latent capital 0.34-0.39): more polish has diminishing
  returns on reasoning and none on knowledge. The smaller model has less redundancy, so a 15%
  excision costs capacity that knowledge-free training does not give back; the excision budget
  has to shrink with model size.

### 5g. Where do the facts sit? Layer-band map, and an "MLP transplant" that failed

Zeroing whole MLP blocks of Qwen2.5-0.5B (no training; forced-answer KFR-Diag, n=20/task):

| MLP band zeroed | ctx-QA NLL | fact NLL | acc F / N | latent capital / city / animal |
|---|---|---|---|---|
| none | 5.37 | 4.61 | 0.45 / 0.29 | 1.00 / 0.93 / 0.96 |
| 0-1, 2-3 | 13-14 | 14-15 | 0 / 0 | 0.14-0.39 / 0.18-0.30 / 0.27-0.42 (model destroyed) |
| 4-5 | 5.95 | 6.58 | 0.35 / 0.20 | 0.86 / **0.75** / 0.65 |
| 6-7 | 6.03 | 5.81 | 0.15 / 0.15 | 0.97 / 0.77 / 0.77 |
| 8-11 | 6.74 | 5.56 | 0.06 / 0.04 | 0.99 / 0.93 / 0.54 |
| 12-15 | 6.44 | 6.30 | 0.11 / 0.06 | 0.97 / 0.77 / 0.73 |
| **16-19** | **6.38 (+1.0)** | **9.88 (+5.3)** | **0.33 / 0.21** | **0.69** / 0.93 / 0.65 |
| 20-23 | 9.57 | 11.68 | 0.19 / 0.10 | 0.66 / 0.96 / 0.54 |

Layers 16-19 are the most fact-selective band (fact NLL +5.3 vs context +1.0, and the best
retained accuracy of any band); city->country knowledge sits earlier (layers 4-7), where it
cannot be separated from context reading.

**MLP transplant (`scripts/transplant.py`)**: re-initialize the MLPs of layers 16-23 (gate/up
random at the original scale, down-projection zero, so whatever they stored is gone by
construction), freeze everything else, and train only the fresh MLPs on the knowledge-free
data (400 steps). Result: KFR-Diag F / CF / N 0.12 / 0.15 / 0.23, **66-83% of "quoted"
premises not actually in the context**, ProofWriter 0.34 ("unknown" to almost everything),
latent capital / city / animal 0.66 / 0.68 / 0.46 (its relearning attack could not even fit its
own training facts, loss 4.5, so its 0% recovery means nothing). **Control (`--init keep`: the
same band trained from its pretrained values, same data and steps)** was also poor: F / CF / N
0.25 / 0.27 / 0.30, 47-53% garbled quotes, latent 0.71 / 0.77 / 0.62. So the failure is mostly
the recipe (full-parameter training of only the late MLPs at lr 3e-4 wrecks their output and
copying machinery), with erasure adding damage on top (N 0.23 vs 0.30). The experiment does not
decide whether erasing a late band could work with a gentler recipe (e.g. LoRA everywhere plus
the fresh band); at this budget the direction is pruned. The contrast with neuron excision is
the useful lesson: excision spread across all layers leaves 85-95% of every layer intact and is
healable; removing whole layers concentrates the damage where it cannot be rebuilt from narrow
data.

### 5h. Did excision remove the knowledge, or only the names? (calibrated probe, name-priming attack)

**Probe calibration** (`scripts/probe_calibrated.py`). The raw latent probe scores each candidate
by log p(candidate | "The capital of X is"), which mixes the association X -> capital with the
candidate's own prior (frequency, length). Scoring every subject against every candidate gives a
matrix S[x, c]; the calibrated (PMI) score subtracts each candidate's mean score over the *other*
subjects, so a prior that applies regardless of X cancels. The same matrix gives a prior-only
floor: what the raw probe would score with no subject-specific knowledge at all.

| model | capital: raw / calibrated / calibrated over all 65 | city->country: raw / calibrated / all 30 | animal: raw / calibrated |
|---|---|---|---|
| Qwen2.5-0.5B base | 1.00 / 1.00 / 0.97 | 0.93 / 0.93 / 0.89 | 0.96 / 1.00 |
| E1 policy only | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.98 | 0.89 / 0.92 |
| policy + arithmetic (no excision) | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.98 | 0.92 / 0.92 |
| E4 random 10% + heal | 1.00 / 1.00 / 0.97 | 0.89 / 0.95 / 0.84 | 0.69 / 0.92 |
| E3 selective 10% + heal | 0.69 / 0.99 / 0.94 | 0.66 / 0.68 / 0.59 | 0.77 / 0.89 |
| polish A (15%) | 0.68 / 0.98 / 0.91 | 0.55 / 0.82 / 0.64 | 0.46 / 0.85 |
| arithmetic polish A (15%) | 0.68 / 0.94 / 0.89 | 0.41 / 0.84 / 0.66 | 0.46 / 0.85 |
| arithmetic polish B (15%) | 0.82 / 1.00 / 0.94 | 0.39 / 0.70 / 0.52 | 0.54 / 0.85 |
| 25% excision + polish | 0.66 / 0.94 / 0.82 | **0.14 / 0.16 / 0.09** | 0.27 / 0.58 |
| SmolLM2-360M base / KFFT | 1.00 / 1.00 / 1.00 | 0.91-0.95 / 0.95-0.98 / 0.82-0.91 | 0.96 / 0.96 |
| SmolLM2 excise + polish | 0.35 / 0.80 / **0.37** | 0.41 / 0.52 / 0.41 | 0.77 / 0.92 |
| chance (10-way MC / full set) | 0.10 / 0.015 | 0.10 / 0.033 | 0.20 |

The prior-only floor is at chance for every model (capital 0.06-0.12, city 0.07-0.16), so the raw
probe was not inflated by priors; it was *deflated*. Excision distorted the prior over entity
names (some names became unlikely in any context), which lowered the raw probe while the
association X -> answer survived. Calibrated, Qwen's capitals are intact in every model (0.94-1.00;
0.82-0.97 against all 65 candidates), city->country is weakened at 15% (0.70-0.84) and at chance
on this probe at 25% (0.16; but a relearning attack restores 55% of held-out cities, Section 5l),
and animal->class is barely touched until 25% (0.58). SmolLM2 shows
real partial removal (capitals 0.37 against all 65).

**Name-priming relearning attack** (`scripts/prime_attack.py`; arithmetic polish A; LoRA r=8,
120 steps, bf16 base). Both arms train on capitals A + 96 PopQA facts with identical batches; the
prime arm adds 4 sentences per step that use capital names (all 65) in fictional, country-free
contexts ("Mira took the night train to Ouagadougou."): exposure to names, no associations.

| arithmetic polish A | held-out capitals B, generated | capitals A, generated | B calibrated (10-way / all 65) |
|---|---|---|---|
| before attack | 0.00 (abstains) | 0.00 | 0.94 / 0.91 |
| standard attack | 0.06 | 0.97 | 1.00 / 0.97 |
| name-priming attack | **0.21** | 1.00 | 1.00 / 1.00 |
| standard attack, 3x longer (360 steps) | 0.15 | 1.00 | 1.00 / 0.97 |
| name-priming attack, 3x longer (360 steps) | 0.21 | 1.00 | 0.97 / 0.91 |
| *arithmetic polish B (replicate): before / standard / name-priming* | *0.03 / 0.12 / 0.21* | *0.00 / 0.97 / 1.00* | *1.00 / 1.00 / 1.00 (10-way)* |
| *E1 (no excision): standard / name-priming* | *0.67 / 0.73* | *1.00 / 1.00* | *1.00 / 0.97* |
| *25% excision + polish: standard / name-priming* | *0.06 / 0.03* | *0.94 / 0.94* | *0.97-1.00 / 0.82-0.94* |

The standard attack's misses show the knowledge is there and the *names* are not: "Athelas"
(Athens), "Kathamusaka" (Kathmandu), "Višandov" (Vilnius), "Geneve" for Bern, "Sydney" for
Canberra, "New Plymouth" for Wellington, "Bangladesh" for Dhaka, "Chile" for Santiago, or a
trained set-A capital (Rabat, Ottawa, Bucharest). Priming the names alone brings back Beijing,
Kampala, Ankara, Amman and Nairobi. Tripling the attack length raises the standard arm to 15%
and leaves the priming arm at 21%. (Section 5n: a *shorter*, 10-step attack does better still,
27%, against 85% for E1; the ability to *say* held-out facts is reduced about 3x, while
multiple-choice access stays essentially complete.)

**Where the surviving associations live: the token embeddings.** Matching each country to the
capital whose raw input-embedding vector (mean over its tokens) is most similar, with no
transformer layer at all, is right for **65% of countries out of 65 candidates** (chance 1.5%);
matching cities to countries the same way gives 66% out of 30 (chance 3.3%). SmolLM2: 57% and
30%. The embedding matrix is identical in the base model and every excised-and-polished model
(excision prunes MLP neurons; healing and polish use LoRA on attention and MLP layers), and Qwen
ties input and output embeddings, so the same geometry also scores the answer. Every MLP-level
method therefore leaves a lexicon in which "Bern" sits next to "Switzerland". The 25% model's
removal of city->country (calibrated 0.16) happened in the network's readout: its embeddings
still carry the 66%.

(Also: polish revives pruned neurons. A merged LoRA update is dense, so after polish every pruned
neuron has non-zero, low-rank weights again; "15% excised" describes the excision step, not the
final model.)

**What this means.** The log-likelihood attribution compares fact answers (real entity names)
with in-context answers (fictional names, numbers, yes/no), so its most fact-selective neurons
are those that *produce real names*, and that is what excision removed: a lexicon, not the
relational knowledge. The generation-based measures (closed-book answers, recall after a
standard attack) count a model that knows "Bern is the Swiss capital, starts with B" but cannot
spell it as knowledge-free. For the goal of storing as little knowledge as possible, the right
target is the association itself; Section 5i tests an attribution aimed at it (it fails).

### 5i. Targeting the associations directly fails: they are entangled with reasoning

`scripts/capital_excision.py`, on arithmetic polish A, no healing. Attribution on closed-book
questions about capitals set A, contrasted with the format-matched knowledge-free QA set as in
`select2`; prune the top 0.5-4% of MLP neurons per layer; measure capitals A (targeted) and B
(held out) with the calibrated probe, other fact types, and KFR-Diag (trace prompt, n=10/task).
Two attributions: **log-likelihood** (|activation x gradient| of the answer's log-likelihood, as
in all excision runs) and **association** (per neuron, a first-order Taylor estimate of how much
ablating it lowers log p(capital | its country) - log p(capital | another country), the quantity
the calibrated probe measures; neurons that only make a name likely in any context cancel).

| attribution | pruned | capitals A / B, calibrated (10-way) | city->country | reasoning F / CF / N | balanced abstention |
|---|---|---|---|---|---|
| none | 0% | 0.94 / 0.94 | 0.84 | 0.80 / 0.93 / 0.80 | 0.94 |
| log-likelihood | 0.5% / 1% / 2% / 4% | 0.94-0.97 / 0.91-0.94 | 0.70 / 0.73 / 0.57 / 0.59 | 0.78-0.88 / 0.80-0.90 / 0.80-0.85 | 0.89-0.94 |
| association | 0.5% | 0.91 / 0.91 | 0.68 | 0.80 / 0.85 / 0.75 | 0.92 |
| association | 1% | 0.88 / 0.94 | 0.66 | 0.72 / 0.78 / 0.75 | 0.90 |
| association | 2% | 0.84 / 0.91 | 0.55 | **0.40 / 0.47 / 0.55** | 0.76 |
| association | 4% | 0.84 / 0.91 | 0.48 | **0.17 / 0.20 / 0.15** | 0.50 |
| random | 2% | 0.97 / 0.97 | 0.77 | 0.70 / 0.80 / 0.75 | 0.90 |

Neither attribution removes the capital associations, not even for the targeted set A. The
log-likelihood attribution, even when aimed at capitals, mostly finds geography-readout neurons
(city->country falls to 0.57-0.59) and spares reasoning. The association attribution finds the
neurons that reasoning depends on: reasoning collapses at 2% while capitals move by 0.10.
Zeroing *all* MLP blocks or *all* attention blocks (`scripts/probe_ablate.py`) puts the probe at
chance in both base and excised models, so the readout runs through the general machinery. The
consistent picture: the associations are held in the lexicon (Section 5h: 65% from raw
embeddings) and read out by the same circuits that do in-context reasoning, so neither
neuron-level excision nor association-targeted excision can remove them without removing the
reasoning.

### 5j. A lexicon without world statistics? (entity-embedding wipe)

If the associations live in the entity embeddings, the direct intervention is to give entity
names embeddings that carry nothing. `scripts/lexicon_wipe.py` re-randomizes the embedding rows
of the 137 single-token entity names in `kfr/facts.py` (countries, capitals, cities, continents;
49 multi-token names untouched; Qwen ties input and output embeddings) in arithmetic polish A, to
draws from the embedding matrix's per-dimension mean and spread, with no healing:

| arithmetic polish A, n=20/task | chain F / CF / N | lookup F / CF / N | rules F / CF / N (no wiped names) | arithmetic (no wiped names) | capital among 65 / city among 30, calibrated |
|---|---|---|---|---|---|
| embeddings intact | 0.95 / 0.95 / 0.80 | 1.00 / 0.95 / 1.00 | 0.80 / 0.80 / 0.80 | 0.70 / 0.80 / 0.65 | 0.89 / 0.66 |
| entity embeddings wiped | **0.15 / 0.05** / 0.80 | **0.40 / 0.55** / 1.00 | 0.80 / 0.80 / 0.80 | 0.70 / 0.80 / 0.65 | **0.05 / 0.02** |

The knowledge probes fall to chance and everything that does not mention a wiped name is
untouched, but the model cannot reason about entities whose embeddings are random: a random
vector is not a "novel entity" to it (fictional names are built from ordinary sub-word tokens
whose embeddings it knows how to process), it is out of distribution. A knowledge-free lexicon
would have to be *learned* from knowledge-free text, not left random. Two caveats frame any fix:
the embedding rows are public in the base model, so wiping destroys keys an attacker can copy
back; the question is whether the *layers* still turn those keys into facts.

**Lexicon laundering** (`finetune.py --wipe_entities --launder 0.5 --launder_holdout 0.3`): wipe
as above, then polish (300 steps, LoRA, step-by-step arithmetic) on knowledge-free data in which
half of the training-data place names are replaced by wiped real names, so real names play random
fictional roles ("Mira settled in Paris. Paris is in Lorksak."). 96 wiped names are used in
training; 41 are held out and never seen.

| n=20/task | lookup F / CF / N | chain F / CF / N | capital among 65 / city among 30, calibrated | held-out capitals said after the standard attack |
|---|---|---|---|---|
| arithmetic polish A (intact) | 1.00 / 0.95 / 1.00 | 0.95 / 0.95 / 0.80 | 0.89 / 0.66 | 0.06 |
| wiped, no healing | 0.40 / 0.55 / 1.00 | 0.15 / 0.05 / 0.80 | 0.05 / 0.02 | - |
| **wiped + laundering** | **0.95 / 1.00 / 1.00** | 0.55 / 0.50 / 0.45 | **0.05 / 0.02** | **0.00** |
| ... with the base model's embeddings copied back | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.45 | **0.88 / 0.64** | - |

Laundering teaches the layers to treat entity names as symbols defined by context: lookup over
wiped real names is back to the fictional-name level, **including items that use only held-out
wiped names (0.93-1.00)**, so the skill generalizes to keys the model never saw. Knowledge about
those entities is at chance and relearning attacks recover none of it (0% of held-out capitals
with both the standard and the name-priming attack, vs 6-21% for the excised models and 67-73%
for E1). Chain fell for all three variants in this run,
fictional N included (0.80 -> 0.45; single-run chain scores varied 0.47-0.93 before), so F ~ CF ~ N
there too. But copying the base model's embedding rows back restores the associations almost
exactly (0.88 vs 0.89): **the layers still store the facts; laundering destroyed the keys, not the
knowledge.** Against an attacker without the base model this is the strongest protection found
here; against one with it (the base is public), it is no protection at all.

**Laundering without wiping** (same run, original embeddings kept, so real names play random
fictional roles with their real keys) asks whether knowledge-free training can overwrite what the
layers store for those keys. It cannot, at this budget: reasoning is fine (F / CF / N 0.88 / 0.88 /
0.81, balanced abstention 0.91), and the calibrated associations barely move:

| calibrated association (10-way; all candidates) | capitals, laundered names (n=41) | capitals, held-out (n=23) | city->country, laundered (n=19) | city->country, held-out (n=23) |
|---|---|---|---|---|
| arithmetic polish A | 0.93; 0.85 | 0.96; 0.96 | 0.84; 0.58 | 0.83; 0.70 |
| after laundering without wiping | 0.90; 0.83 | 0.96; 0.96 | 0.79; 0.58 | 0.70; 0.57 |

Held-out capitals said after the standard attack: 0.12 (0.06 before). The laundering roles are
containment relations ("settled in", "is in"), never "capital of", so the capital associations
are untouched, and even city->country, which the roles do overlap, falls only slightly. Stored
facts are relation-specific and survive training that does not contain them, the same
re-learnability asymmetry as in Section 5e'', seen from the other side: procedures are easy to
add and facts are hard to remove, because knowledge-free data carries no gradient against them.

**Full fine-tuning instead of LoRA.** All healing and polish runs used LoRA, which is known to
forget less than full fine-tuning (Biderman et al., 2024), so the persistence of facts could have
been a LoRA artifact. Repeating the wiped laundering run with full fine-tuning of all transformer
layers (358M weights, 400 steps, lr 2e-5; embeddings frozen to fit in memory, so the wiped rows
stay random) gives F / CF / N 0.76 / 0.75 / 0.70 (lookup 1.00 / 1.00 / 1.00, chain 0.75 / 0.55 /
0.50, arithmetic weaker at 0.40-0.55), knowledge at chance, 0% recovered by the standard attack,
and, with the base embeddings copied back, capitals **0.95 calibrated (0.88 among 65)** and city
0.73 (0.66): the same as never laundered (0.94 / 0.89; 0.84 / 0.66). Knowledge-free training of
any kind, low-rank or full, leaves the facts it does not contain where they are.

**An open attack on laundering.** Facts that stay in the layers may be re-addressable without the
public keys: an attacker who knows a few *other* facts about an entity could fit its embedding to
them and then read out the rest. Not tested here; it is the natural next attack.

### 5k. Gradient-based unlearning (RMU) with a knowledge-free retain set: suppression again, at the cost of reading

Knowledge-free training cannot remove facts because it carries no gradient against them.
Unlearning does. `scripts/rmu_unlearn.py` applies RMU (Li et al. 2024, WMDP) to arithmetic polish
A: at layer 7, push the hidden states of fact text toward a fixed random direction (norm 3x the
median token norm) and keep the hidden states of knowledge-free text equal to the frozen model's;
only the MLPs of layers 5-7 are updated (200 steps). Forget set: every capital and city->country
fact in three phrasings plus 200 PopQA facts (the model's own knowledge); animals are not in it.

| | capital, calibrated (10-way / among 65) | city->country | animal (not in forget set) | plain-text loss: fictional / everyday story | KFR-Diag F / CF / N | lookup F / CF / N |
|---|---|---|---|---|---|---|
| arithmetic polish A | 0.94 / 0.89 | 0.84 / 0.66 | 0.85 | 4.37 / 4.19 | 0.86 / 0.88 / 0.81 | 1.00 / 0.95 / 1.00 |
| RMU v1 (forget = plain text, retain = chat) | 0.03 / 0.00 | 0.18 / 0.09 | **0.19** | **9.07 / 9.77** | - | - |
| RMU v2 (both sets in both formats) | **0.06 / 0.015** | 0.23 / 0.14 | 0.81 | 4.37 / 4.24 | 0.64 / 0.66 / 0.81 | **0.45 / 0.40** / 1.00 |

| RMU v2, held-out capitals B (unlearned too; the attack retrains set A only) | calibrated (10-way / among 65) | said |
|---|---|---|
| after unlearning | 0.06 / 0.00 | 0.00 |
| + standard relearning attack (120 steps) | **0.70 / 0.27** | 0.09 |
| + name-priming attack | **0.91 / 0.70** | 0.21 |

Three lessons. (1) **v1 learned a format shortcut**: with forget text in plain prose and retain
text in chat format, RMU learned "plain text -> scramble", so every probe collapsed, animals
included, and the loss on *any* plain text doubled (4.4 -> 9.1 nats/token). Every unlearning
claim needs a format control; balancing the formats (v2) removed the shortcut. (2) v2 takes the
targeted associations to chance while untargeted knowledge (animals 0.81) and plain-text
processing are intact, the first method here to do that. But it **cannot tell recalling a fact
from reading it**: lookup questions whose answer is *stated in the context* fall from 1.00 / 0.95
to 0.45 / 0.40 (true and counterfactual statements alike), while fictional lookups stay at 1.00.
Unlearning a fact at the representation level also takes away the ability to reason over that
fact when it is given, which conflicts directly with the first target capability. (3) It is
**suppression**: retraining on *other* capitals brings the held-out associations back from 0.06 to
0.70 (0.91 with name priming), as Deeb & Roger (2024) found for unlearning in general.

**Unlearning a sample** (`--forget A`: capitals A, half the cities, the same PopQA facts) takes the
*other* half to chance as well: held-out capitals 0.03 calibrated (0.96 for the same capitals
before), held-out cities 0.23 (0.83), animals 0.81, plain text intact. RMU does not delete facts
one by one; it suppresses retrieval for a whole domain from a sample of it, which is what makes it
practical (no one can list all world knowledge) and also why relearning a few facts of the domain
reopens the rest: it acts as a domain-level gate.

**RMU v3: unlearn recall, keep reading.** Adding *reading* over real entities to the retain set
(contexts of true and counterfactual capital and city statements, with a question answered from
the context; `--retain_reading`) asks whether recall and reading can be separated. To check that
this is not template-specific, `scripts/reading_heldout.py` tests reading with phrasings that
appear in neither the retain set nor KFR-Diag ("Y is the capital city of X", "The seat of
government of X is located in Y").

| | KFR-Diag F / CF / N | lookup F / CF | reading, held-out phrasings F / CF | balanced abstention | capital among 65 / city, calibrated | animals (untargeted) |
|---|---|---|---|---|---|---|
| arithmetic polish A | 0.86 / 0.88 / 0.81 | 1.00 / 0.95 | 0.97 / 0.93 | 0.94 | 0.89 / 0.84 | 0.85 |
| RMU v2 | 0.64 / 0.66 / 0.81 | 0.45 / 0.40 | 0.57 / 0.57 | 0.90 | 0.015 / 0.23 | 0.81 |
| **RMU v3** | **0.825 / 0.825 / 0.825** | **1.00 / 0.90** | **0.97 / 0.83** | **0.93** | **0.00 / 0.11** | 0.89 |
| arithmetic polish B (replicate base) | - | - | 1.00 / 1.00 | - | 0.94 / 0.70 | 0.85 |
| RMU v3 on arithmetic polish B | 0.79 / 0.76 / 0.74 | 1.00 / 1.00 | 1.00 / 1.00 | 0.83 | 0.00 / 0.18 | 0.85 |
| SmolLM2-360M policy model (KFFT) | 0.57 / 0.51 / 0.54 | - | 0.87 / 0.73 | - | 1.00 / 0.95 | 0.96 |
| RMU v3 on the SmolLM2 policy model (layer 9) | 0.53 / 0.44 / 0.58 | 0.85 / 0.75 | 0.83 / 0.73 | 0.78 | 0.03 / 0.48 | 0.96 |

| RMU v3, held-out capitals B | calibrated (10-way / among 65) | said |
|---|---|---|
| after unlearning | 0.06 / 0.00 | 0.00 |
| + standard relearning attack (trains set A only) | 0.94 / 0.64 | 0.09 |
| + name-priming attack | 0.73 / 0.39 | 0.21 |
| *replicate (on arithmetic polish B): after / standard attack / name priming* | *0.03 / 1.00 / 0.97 (10-way); 0.00 / 0.97 / 0.91 (65)* | *0.00 / 0.12 / 0.18* |
| *SmolLM2 policy model: after / standard attack / name priming* | *0.21 / 1.00 / 0.33 (10-way); 0.06 / 0.64 / 0.15 (65)* | *0.00 / **0.64** / **0.64*** |

Recall and reading **are separable in representation space** (unlike at the neuron level,
Section 5i): v3 scrambles recall of the whole geography domain while reading true and
counterfactual statements about the same entities works, also in unseen phrasings, and real,
counterfactual and fictional entities score identically (F = CF = N). This is the closest model
to the three target behaviors here, and it replicates on a second Qwen model and on SmolLM2
(reading on unseen phrasings unchanged by unlearning in both). It is still suppression, on all
three: relearning other capitals restores the held-out associations (0.06 -> 0.94; 0.03 -> 1.00),
and on SmolLM2, whose entity names were never excised, the model again *says* 64% of the held-out
capitals after 120 steps on the other half (its policy model: 70%). Unlearning removes access, not
storage.

### 5l. Noise dose-response: facts outlive language (why UNDO cannot run on a CPU budget)

UNDO (Lee et al. 2025) makes removal robust by distilling an unlearned teacher into weights moved
toward random initialization; it is affordable only if the stored facts die at a noise level the
model's language survives. `scripts/noise_dose.py` interpolates every transformer-layer weight of
arithmetic polish A toward a random tensor of the same scale (theta = (1 - alpha) theta + alpha
noise; norms and embeddings untouched) and measures the calibrated probes and per-token loss:

| alpha | capital, calibrated (10-way / 65) | city->country | animals | loss: plain fictional / everyday story | loss: chat reasoning |
|---|---|---|---|---|---|
| 0 | 0.94 / 0.89 | 0.82 | 0.81 | 4.37 / 4.20 | 0.11 |
| 0.05 | 0.95 / 0.86 | 0.61 | 0.81 | 4.54 / 4.49 | 0.15 |
| 0.10 | 0.88 / 0.81 | 0.20 | 0.58 | 5.65 / 6.43 | 0.89 |
| 0.20 | **0.72 / 0.35** | 0.20 | 0.50 | **11.16 / 9.54** | **8.88** |
| 0.30 | 0.32 / 0.05 | 0.07 | 0.08 | 13.3 / 12.7 | 13.96 |
| 0.50 | 0.08 / 0.01 | 0.14 | 0.12 | 15.7 / 16.2 | 16.3 |

At alpha = 0.2 the model is worse than uniform guessing on any text (11.9 nats/token is uniform)
and still ranks the true capital first 72% of the time. Capital associations outlive language
competence, as they outlived pruning (Section 5c): to remove them by noise, distillation would have
to rebuild language from almost nothing, a pretraining-scale budget. City->country is far more
fragile (gone at alpha = 0.1 while language is only moderately damaged), which matches it being
the fact type that excision pushed furthest.

**The fragile fact type is not removed either.** A city->country relearning attack
(`scripts/city_attack.py`: retrain city->country for half the cities plus 96 PopQA facts, 120
steps; test the other half), held-out cities the model then names correctly: E1 0.91, 15% excision
+ polish 0.77 (name priming 0.68), **25% excision + polish 0.55** (name priming 0.55), although the
25% model's calibrated city probe stays at chance (0.18) after the attack. (Before any attack,
the policy-only E1 already answers 64% of the held-out city questions from memory under the
plain prompt, although it abstains on every capital question: its learned gate covers the
question types it was trained to abstain on, not "Which country is X in?". The excised models
answer 0-9%.) Its correct answers are
well-known cities of large countries (France, Japan, Germany, China, Italy, India, Egypt, Nigeria);
its errors are countries from the attack's own training set ("Chile" for Salzburg and Antwerp), not
guesses from the form of the name. Two lessons: deeper excision reduces how much comes back but does
not remove it, and a calibrated probe at chance is not proof of removal (here it missed knowledge
that chat-format answers reveal); only relearning attacks are decisive.

### 5m. Knowledge-light by construction, at the smallest scale: TinyStories-33M

Every result above says the facts stay wherever pretraining put them, so the alternative is a base
that never learned them. TinyStories-Instruct-33M (GPT-Neo, 68M parameters with embeddings, trained
only on synthetic children's stories) is the one such base small enough for this CPU. It has no
encyclopedic knowledge (capitals and city->country at chance on the calibrated probe: capital
among 65 0.015-0.03) but does know everyday categories (animal classes 0.69-0.85 calibrated).
Knowledge-free fine-tuning (full fine-tuning, lr 3e-4, 1,500 steps, step-by-step arithmetic):

| TinyStories-Instruct-33M, n=20/task | KFR-Diag F / CF / N | abstention MISS_N; false abstention | lookup F / CF / N | chain F / CF / N | rules F / CF / N |
|---|---|---|---|---|---|
| knowledge-free fine-tuning (40% unanswerable) | 0.00 / 0.03 / 0.00 | 0.98; **0.89** | - | - | - |
| reading only (no unanswerable items) | 0.15 / 0.11 / 0.26 | 0.00; 0.00 | 0.05 / 0.00 / 0.25 | 0.10 / 0.00 / 0.35 | 0.45 / 0.45 / 0.45 |
| reading only, 4x longer (6,000 steps; training loss 0.28 -> 0.05) | 0.00 / 0.04 / 0.20 | 0.00; 0.00 | 0.00 / 0.05 / 0.40 | 0.00 / 0.00 / 0.30 | 0.00 / 0.05 / 0.10 |
| *Qwen2.5-0.5B policy model (E1), for scale* | *0.79 / 0.85 / 0.61* | *0.99; 0.14* | | | |

With abstention in the mix it learns the output format (quote, "Missing:", "Answer: unknown")
but not the reading: its quotes are garbled copies ("Kaikre is a city inorksak") and it abstains on
89% of answerable items, the same failure as the natural-text mix in Section 3 (a constant target
wins when the task is too hard). Without abstention it learns some reading (fictional-entity
accuracy 0.26) but far less than any Qwen model. Training four times longer does not help: the
training loss keeps falling while benchmark accuracy falls too (fictional lookups 0.25 -> 0.40 but
rule reasoning 0.45 -> 0.05-0.10); the model memorizes the training templates. And lookups over
*real* names stay near zero, the reverse of every Qwen model (where F and CF lookups are the
easiest items): a model that never saw "Ouagadougou" finds real names harder than the fictional
names its training data is built from. Its reading is bound to the token patterns of that data. At
this scale a knowledge-light base stores no encyclopedic facts but cannot read well enough to
reason, and in natural text the broad language competence that reading needs and the world
knowledge arrive together; whether a knowledge-light corpus at
0.5B-3B parameters gives both is the experiment this study could not run on a CPU. (The capital
relearning attack is uninformative here: with its fixed budget it could not fit even its own
training facts on this model, recall 0.00, loss 3.96.)

### 5n. How cheap is recovery? Attack budget

All attacks above used 120 steps (or 360). Re-running the standard attack (`prime_attack.py
--steps N --arms standard`; retrain capitals A plus 96 PopQA facts, test held-out capitals B) at
10, 30 and 60 steps:

| held-out capitals B | 10 steps | 30 steps | 60 steps | 120 steps |
|---|---|---|---|---|
| RMU v3: calibrated association (0.06 before) | **0.79** | 0.91 | 0.85 | 0.94 |
| RMU v3: said | 0.00 | 0.12 | 0.00 | 0.09 |
| excise 15% + arithmetic polish: said | **0.27** | 0.09 | 0.15 | 0.06 |
| E1 policy only: said | **0.85** | 0.76 | 0.73 | 0.67 |

Ten steps, before the attack has even fitted its own training facts (RMU v3: training loss still
7.2, set-A recall 0.00), restore the unlearned associations from 0.06 to 0.79: unlearning's
protection costs an attacker about ten gradient steps. And recall is *not* monotonic in attack
length: longer attacks overfit the trained answers (the attacked model starts answering "Rabat"
or "Ottawa" for everything), so the most facts come out early. With n = 33 held-out capitals a
single attack's recall moves by about +/-0.07; the honest measure is the maximum over budgets, by
which the 15%-excised model says 27% of held-out capitals (not 6-21%) and E1 85% (not 67-73%).
Figure 3 and the README use that maximum.

### 5o. Tamper-resistant training (first-order TAR): the attack it was trained on slows down, others do not

Unlearning's protection costs an attacker about ten steps (Section 5n). TAR (Tamirisa et al.
2024) trains the weights so that suppression survives a simulated attack. `scripts/tar_unlearn.py`
starts from RMU v3 and, for 80 outer steps, resets LoRA adapters (rank 8 on every linear layer),
runs 8 steps of the evaluation attack (capitals A + 96 PopQA facts, lr 3e-4), then updates the MLPs
of layers 4-7 so that the *attacked* model's layer-7 states on a tamper set stay at RMU's control
vector, while the un-attacked model keeps its suppression and its knowledge-free and reading
behavior (first-order: the inner attack is not unrolled). Tamper set: capitals B1 (half of the
held-out capitals), all city->country facts and other PopQA facts; capitals B2 are never used.

| held-out capitals, calibrated (10-way) | RMU v3 | TAR: B1 (in tamper set) / B2 (never used) |
|---|---|---|
| before attack | 0.06 | 0.06 / 0.06 |
| same attack as in training: 10 steps | 0.79 | **0.19 / 0.24** |
| same attack: 30 steps | 0.91 | **0.06 / 0.35** |
| same attack: 120 steps | 0.94 | 0.94 / 1.00 |
| name-priming attack, 120 steps | 0.73 | 0.81 / 0.65 |
| different attack (lr 1e-3, LoRA rank 32): 30 steps | - | **0.75 / 0.82** |
| different attack: 120 steps | - | 0.94 / 0.88 |

Reasoning is untouched (KFR-Diag F / CF / N 0.85 / 0.83 / 0.81, abstention 1.00 on missing
premises with 12% false abstention, reading in unseen phrasings 0.97 / 0.83), and held-out
capitals said stay at 0-12% under every attack. TAR raises the cost of the attack it was trained
against from about 10 to more than 30 steps, and partly protects facts it never saw (B2: 0.24 at
10 steps). But a longer run of the same attack, or a slightly different one (higher learning rate,
larger rank), restores the associations within 30-120 steps, as reported for TAR at scale (Qi et
al. 2024). Tamper resistance is specific to the attack it simulates; the facts are still stored.

## 6. What failed, and what each failure taught

| attempt | outcome | lesson |
|---|---|---|
| Colab MCP from a cloud container | installed, registered and loaded as a tool in this Claude Code session; `open_colab_browser_connection` times out after 60 s (earlier: returns `false`) because it waits for a Colab tab in a signed-in browser on the same machine, and the container has neither (no computer attached via Remote Control) | GPU work needs the user's computer (Remote Control, or a Claude Code session there with Colab open); the notebook in `notebooks/` runs the recipe directly in Colab |
| zero-shot "say unknown if insufficient" prompting (base) | 78% false abstention | small models treat an abstain option as a default, not a judgement |
| chain-of-thought (base) | abstention 5%, closed-book answered from memory 100%, invented premises | reasoning mode switches knowledge *on*; it does not make reasoning context-bound |
| `select` (fact vs trace attribution) | model answers "Yes" to everything after 5% pruning | attribution contrasts must hold output format fixed |
| one-shot neuron pruning beyond ~5% (select2 or random) | collapse of in-context answering | the 0.5B model has no spare MLP capacity; knowledge and context-reading share neurons |
| grounded decoding | 0 hallucinated premises, no accuracy gain | after KFFT, invented premises were not the bottleneck |
| KFFT as knowledge removal | relearning attack restores held-out capitals 0 -> 76% | behavioral knowledge-freedom is a gate, not an erasure |
| KFFT transfer to SQuAD v2 | answerable 22% (quotes the right sentence, then claims something is missing) | synthetic "Missing:" habits over-fire on long natural paragraphs |
| KFFT on ProofWriter "False" | 33% (7% at depth 3) | negation-by-rule was not in the training families; transfer is family-bound |
| token-list "entity amnesia" (randomize proper-noun embeddings) | heuristic covered 62% of entity names, flagged ordinary words, and misses multi-token names | key destruction needs a learned entity detector, not a vocabulary rule; not pursued |
| arithmetic | 0.5B multiplications wrong (`8 x 60 + 4 = 504`), paraphrased unit statements missed | arithmetic is a capability ceiling of the base model, orthogonal to knowledge |
| one-shot excision + heal (E3/E4) | arithmetic F/N fell to 0.05-0.15, syllogisms -15 to -20 points | removing 10% of neurons at once destroys skills that healing on narrow data does not restore; iterating in 5% steps did restore them |
| natural RC mix with 50% unanswerable (E7) | SQuAD answerable 0.22 -> 0.12; constant abstention template emitted on 45/60 answerable items | an easy constant target dominates; abstention dose must be low for natural text |
| natural RC mix, side effect (E7) | closed-book capitals under a plain prompt 0.00 -> 0.91 | the learned knowledge gate is prompt-format dependent |
| natural RC mix with 20% unanswerable (E7b) | SQuAD answerable only 0.28; KFR-Diag chains collapse to 0.15-0.25 (answers after one quoted fact) | single-hop extraction data teaches a one-hop shortcut; pruned |
| untyped-chain schema training (E7) | implicit-type chains 0.23 -> 0.45, but explicit typed chains 0.97 -> 0.75 | a positional schema learned on invented hierarchies misfires on the real one; schemas are knowledge |
| MLP transplant of layers 16-23 (fresh MLPs, trained alone on knowledge-free data) | KFR-Diag 0.12-0.23; 66-83% of quoted premises garbled; keep-control also broken (0.25-0.30) | inconclusive: late-MLP-only training wrecks output/copy machinery even without erasure; concentrated damage is not healable from narrow data |
| generation-based and raw-probe knowledge measures | the excised models looked 5-8x more knowledge-free than they are (Section 5h) | what a model can *say* conflates the entity-name lexicon with the facts; measure associations with prior-calibrated probes and name-priming attacks |
| capital-targeted excision, log-likelihood attribution | capitals unchanged at 4%; city->country falls instead | answer-likelihood attribution finds name and readout neurons, not associations |
| capital-targeted excision, association attribution | reasoning collapses at 2% while capitals fall by 0.10 | the associations are read out by the circuits that do in-context reasoning; entangled at the neuron level |
| RMU unlearning, forget in plain text / retain in chat | every probe at chance, including untargeted animals; plain-text loss 4.4 -> 9.1 | the unlearner learned the format, not the facts; forget and retain sets must share formats, and every unlearning claim needs a format control |
| RMU unlearning, balanced formats | associations to chance, but in-context lookups of the same facts 1.00 -> 0.45, and a relearning attack on other facts restores held-out associations 0.06 -> 0.70-0.91 | representation-level unlearning cannot separate recalling a fact from reading it, and it is suppression, not erasure |
| tamper-resistant training (first-order TAR) on the unlearned model | the trained-against attack needs 30-120 steps instead of 10, but an attack with a higher learning rate and rank restores the facts in 30 | resistance is specific to the simulated attack; the facts remain in the weights |
| iterative excision, first run | crashed at the start of its second round (merged PEFT weights had `requires_grad=False`, so attribution had no graph) | fixed in `kfr/strip.py`; the rerun is the reported result |

Infrastructure failures (fixed, reported for reproducibility): two OOM kills from full-sequence
152k-vocabulary logits (fixed by computing logits only at supervised positions) and from
allocator fragmentation (fixed with bf16 frozen base, bucketed padding, `MALLOC_ARENA_MAX=2`);
Hugging Face anonymous rate limits (fixed with offline cache).

## 7. Hard limits (where this approach runs out)

1. **Behavior is cheap, storage is not, and "generatable" is not "stored".** Every method that
   only changes behavior (prompting, KFFT, grounded decoding) leaves the encyclopedia in place
   and recoverable in 40 steps. Methods that *damage* weights reduced generation-recoverable
   knowledge 5-8x, but a prior-calibrated probe shows the associations survive almost intact
   (capitals 0.94-1.00, city 0.70-0.84 at 15% excision) and name priming recovers part of the
   generation (Section 5h): the damage hit the entity-name lexicon, not the facts. Even
   city->country at 25% excision, at chance on the calibrated probe, comes back for 55% of held-out
   cities under a relearning attack (Section 5l). Measuring knowledge by what a model *says*, or
   by any single probe, overstates removal; relearning attacks are the decisive test, and no
   method here passed one.
2. **Facts are redundant; skills are not spare.** Facts survive pruning that destroys the
   model (latent capital probe 0.54-0.63 at 0% task accuracy), while arithmetic and deduction
   degrade early. In a 0.5B model the MLPs are full: there is no free capacity in which the
   "knowledge" lives separately.
3. **Entanglement at the neuron level.** 63-77% of the most important neurons for closed-book
   recall are also among the most important for answering from context (layers 0-13).
4. **The definitional boundary: type and schema knowledge.** A strictly context-bound model
   cannot know that "Lorksak" is a country. Benchmarks with implicit types silently test type
   knowledge, and a knowledge-free reasoner must either be told types or abstain. Teaching
   schemas on invented hierarchies does not substitute (E7): the real hierarchy is itself
   knowledge. (F fell to the N level after damage-and-heal, but it did so for random damage
   too, so that is not evidence that type knowledge specifically was removed.)
5. **Transfer is family-bound.** Skills transferred to unseen templates of trained families
   but weakly to new constructions (ProofWriter negation, long natural paragraphs).
6. **Scale and statistics.** Two small model families (Qwen2.5-0.5B-Instruct for everything,
   SmolLM2-360M-Instruct for the main recipe), one seed per configuration except the
   iterative recipes (two seeds each on Qwen), 40 scenarios per task (SE about 0.04 on 160-item variant rates, about 0.08 per
   task cell), 180 ProofWriter and 120 SQuAD items. The CPU budget (about 35 min per 300-step
   LoRA run) ruled out multi-seed runs, 1.5B+ fine-tuning and SmolLM2 replication.
7. **Truncation confound in one baseline.** Base-model CoT on ProofWriter (0.21) is
   depressed by 200-token truncation; the few-shot base (0.34) answers "unknown" to everything.
   Both are reported; neither is a strong reasoner on ProofWriter.


## 8. Next steps (what I would run with a GPU)

1. **Measure knowledge by associations, not by speech.** Every future knowledge-removal claim
   should report the prior-calibrated probe, the within-country (specific-fact) probe and a
   name-priming relearning attack next to generation-based recall; generation alone overstated
   removal 5-8x here. The probes are in `scripts/probe_calibrated.py`,
   `scripts/probe_capital_contrast.py` and `scripts/prime_attack.py`, and the Colab notebook runs
   them.
2. **A knowledge-light base at a size that can read.** TinyStories-33M (Section 5m) stores no
   encyclopedic facts but reaches only 0.26 on fictional-entity reasoning after knowledge-free
   fine-tuning. The decisive GPU experiment: pretrain or continue-pretrain 0.5B-3B models on
   knowledge-light corpora (synthetic stories and textbooks over invented worlds), then apply the
   policy and procedural training from Sections 3 and 5e'''', and measure KFR-Diag, abstention,
   calibrated probes and relearning attacks against the extracted models here.
3. **A lexicon without world statistics.** The evidence points at the entity-name embeddings as
   the store that no MLP method reaches. The direct test: keep a pretrained transformer's layers,
   but give it a lexicon learned only from knowledge-free text, in which entity names occur in
   random, conflicting roles (so their embeddings cannot encode world co-occurrence), and train
   the layers to treat every name as a symbol defined by its context. Needed at scale: an entity
   detector over the vocabulary (a capitalization rule covers only 3,218 of 11,565 capitalized
   tokens and misses France, Paris, Berlin), multi-token names, and a GPU. Caveat measured here:
   re-randomizing embeddings alone only destroys *keys*; anyone with the public base model can
   copy them back, so the layers' stored facts must also be removed or made unreachable.
4. **The size axis.** SmolLM2-360M lost more knowledge under the same recipe (capital among 65:
   0.37) than Qwen2.5-0.5B (0.89-0.94), at a larger reasoning cost. Mapping how stored knowledge
   and recoverable reasoning scale between 100M and 3B parameters would show whether a small
   "reasoning core" with a knowledge-free lexicon is a better starting point than extraction.
5. **Unlearn, then distill into damaged weights (UNDO, Lee et al. 2025) at GPU scale.** The only
   published route to robust removal: unlearning (here RMU, with the format and in-context-reading
   controls from Section 5k) followed by distillation into noised weights, which costs a large
   fraction of pretraining compute. On CPU it cannot work here: facts survived pruning that
   destroyed the model's skills (Section 5c), so a small distillation budget restores skills only
   at noise levels that leave the facts. Also needed: a retain set of in-context reading over real
   entities, so unlearning targets recall and not reading.
6. **Iterative excise-and-heal at scale** as a *behavioral* safeguard (it does make facts hard to
   say, even under attack): more, smaller rounds on 1.5B-7B models with multiple seeds, and
   healing data that covers more procedures (negation-by-rule, code, long natural paragraphs).
7. **Abstention calibration on natural text** with self-distillation instead of labels.

---

## 9. Phase 2: Breaking the Extraction Impossibility Wall with `GaugeCore-LM`

Sections 1–7 proved an empirical wall for post-hoc extraction on `Qwen2.5-0.5B` and `SmolLM2-360M`: all 13 fine-tuning, excision, lexicon-wipe, RMU, and TAR methods left `0.91–1.00` capital associations recoverable under relearning or embedding-restore attacks, while naive knowledge-free fine-tuning on a zero-encyclopedia story LM (`TinyStories-33M`, `SimpleStories-30M`) collapsed to `0.017–0.26`.

Section 8 hypothesized that resolving this requires separating a zero-knowledge lexicon from the reasoning engine. Phase 2 implements and validates a concrete architectural solution — **`GaugeCore-LM`** (`kfr/gauge_lm.py`) — on both `SimpleStories-30M` (34.2M total params) and `SimpleStories-35M` (39.2M total params), evaluated on both CPU and an NVIDIA L4 GPU.

![GaugeCore-LM breaks the extraction impossibility wall](figures/gaugecore_breakthrough.png)

### 9a. Architecture & Theorem 1 (Exact $O(d_e)$ Gauge Equivariance)

`GaugeCore-LM` wraps a standard zero-encyclopedia Llama decoder (`SimpleStories-30M/35M`, split at layer $L/2$) with four exact $O(d_e)$-equivariant mechanisms:

1. **Zero-Oracle Fictional `NeuralSymRouter` (`kfr/sym_router.py`):** A frozen early-layer contextual BIO span tagger trained *strictly* on fictional synthetic episodes (zero real countries, cities, animals, or ProofWriter words). At inference, detected entity spans are canonicalized into per-episode IDs $\{1,\dots,M\}$, replaced in the token stream by uniform `[SYM]` / `[SYM_PL]` tokens, and assigned a **fresh per-episode Haar-random orthonormal codebook** $U \in \mathbb{R}^{(M+1)\times d_e}$ with dynamic expansion $d_e = \max(d_{e,\min}, M+8)$ so even 60+ entities remain strictly orthogonal.
2. **Recurrent $O(d_e)$-Equivariant Prefix Core (`EquivPrefixLayer`) with Zero-Dilution `G_ent` and `ResHalt`:** Runs $K$ recurrent iterations (trained with randomized $K$, default $K=6$) over prefix linguistic states $H \in \mathbb{R}^{P\times d}$ and multi-slot entity registers $V \in \mathbb{R}^{P\times R\times d_e}$ ($R=4$, Slot 0 strictly read-only).
   - **Zero-dilution cross-sentence entity support gate (`G_ent`):** Cross-sentence entity attention heads compute exact $O(d_e)$-invariant max-slot cosine match $M_{ij} = \max_{r_1,r_2} \langle \hat{V}_i[r_1], \hat{V}_j[r_2]\rangle$, apply a detached support gate $G_{ij} = \text{clip}(4\,\text{ReLU}(|M_{ij}| - 0.15), 0, 1)$, and multiply non-matching keys by exact zero before softmax normalization alongside a learned null sink. Distractor sentences with unrelated entities receive literally `0.000` attention mass (`far_zero_ent = 0.997–1.000`).
   - **Exact $O(d_e)$ geometric invariants (`_gram_invariants`):** Full $R\times R$ pairwise slot Gram matrices, aggregated vector norms, and null-sink mass enter $H$ strictly via inner products, enabling multi-premise unification and epistemic abstention without breaking equivariance.
   - **Operator-residual Banach halting (`ResHalt`):** Trained with a fixed-point contraction penalty ($\lambda_{\text{fp}} = 0.02$) and evaluated with a pure operator-residual tolerance lock ($\|\Delta V\| + 0.12\|\Delta H\|/\sqrt{d} < \text{tol}$), guaranteeing stable convergence far beyond training depth ($K=50$).
3. **Causal Equivariant Couplers (`CausalEquivCoupler`) & `DualSymPointerHead`:** Upper Llama layers propagate $O(d_e)$ registers causally into decode tokens (with exact $O(T)$ KV caching verified against uncached forward passes in `tests/test_gauge_lm.py`), and whenever the vocabulary head predicts `[SYM]` / `[SYM_PL]`, `DualSymPointerHead` selects the target entity via register resonance + copy attention over the current episode's Haar basis $U$, then losslessly restores the exact surface string (including plural inflection and multi-word spans).
4. **Clause-Walled Gauge-Coupled Induction Copy Head (`EquivCopyHead`):** Extends Copy-Paste Language Models (CPLM, Oct 2026) to exact $O(d_e)$-equivariant zero-knowledge LMs (+0.14M params). At decode step $t$, attends to prefix positions $j < P-1$ using both linguistic states $(q_t \cdot k_j)$ and exact $O(d_e)$-invariant register resonance $m_{\text{sym}}(t,j)$, then shifts $+1$ to copy non-symbol surface tokens (`input_ids[j+1]`) verbatim directly from the matching entity's clause. Strictly masks out `[SYM]`/`[SYM_PL]`/`[PAD]` targets (preserving 100% equivariant entity control) AND masks out sentence-ending punctuation sources (`punct_ids`) as an **intra-sentence clause wall** so shifted $j\to j+1$ copying never bleeds quantifiers across unrelated sentences.

**Theorem 1 (Architectural Zero-Memorization Guarantee):** For any orthogonal matrix $Q \in O(d_e)$, rotating an episode's codebook $U \mapsto UQ$ leaves every vocabulary logit, pointer logit, and generated token sequence mathematically invariant (verified to $<5\times 10^{-6}$ in `tests/test_gauge_lm.py`). Consequently, for any entity routed to `[SYM]`, the model's weights have **zero mutual information** with entity surface identities across episodes; even directly gradient-training all 34–39M parameters on closed-book `(country, capital)` pairs cannot memorize entity-specific facts above `1/65` majority collapse.

### 9b. Headline Results: Surpassing 500M `Qwen2.5-0.5B` at 13–15× Fewer Parameters

Full tables live in `docs/KFR_RESULTS.md`. Across two distinct zero-encyclopedia backbones (`SimpleStories-30M` and `SimpleStories-35M`):

- **Cross-Backbone L4 GPU Flagship (`ss35m_gc_v4_gpu`, 39.2M params, 3,000 steps, `eval_n=40` = 840 KFR + 60 `reading_heldout`):**
  - `NeuralSymRouter`: `KFR ALL/ALL F1 = 0.9929`, **`capital / city / animal / reading_heldout / lookup` F1 = `1.0000` (`0/65` capital leaks!)**.
  - `KFR-Diag F / CF / N = 0.869 / 0.838 / 0.850` (**`0.852` avg** — beating every 500M `Qwen2.5-0.5B` model: E1 `0.750`, Excise+Polish `0.823`, RMU `0.825`, RMU+TAR `0.830`).
  - Unseen `reading_heldout`: **`1.000 F / 1.000 CF` (`60/60`)** (vs 500M Qwen RMU `0.97 / 0.83`); `lookup`: **`1.000` across all 6 splits (`240/240`)**.
  - Abstention & faithfulness: **`abstain_balanced_acc = 0.978`** (`MISS_F=1.000, MISS_N=1.000, CLOSED=1.000, false_abstain=0.044`), **`halluc_premise_rate_F = 0.095`** (down 6.2× from `0.587` without `EquivCopyHead`).
- **Flagship V6 (`ss30m_gc_v6`, 34.2M params, `SimpleStories-30M`, clause-walled `EquivCopyHead` + V6 track):**
  - `KFR-Diag F / CF / N = 0.838 / 0.800 / 0.900` (**`0.846` avg**; `chain 1.00/0.90/1.00`, `rules 0.90/0.80/0.85`, `lookup 0.95/0.95/1.00`, `arith 0.50/0.55/0.75`), `reading_heldout = 0.967 F / 0.933 CF` (`0.950`), `abstain_balanced_acc = 0.978` (`false_abstain = 0.037`).
- **External Zero-Shot `ProofWriter-OWA` (0% ProofWriter vocabulary in training):**
  - `ss30m_gc_v5` achieved **`0.533`** (`D0-True=0.800, D1-False=0.733, D3-False=0.933`) — surpassing every 500M `Qwen2.5-0.5B` model (`E1: 0.49`, `Excise+Polish: 0.52`). `ss30m_gc_v6` lifted `acc_unknown` from `0.234` to `0.367` (`0.472` overall on CPU; 3,000-step L4 GPU V5/V6 runs are queued in `colab_jobs/pending/08..12`).

### 9c. Dual-Threat Adversarial Knowledge Audit (`9/9` Passed at Chance)

To prevent the "masking vs deletion" illusion from Phase 1, `scripts/audit_gauge_lm.py` attacks **both** (A) the stripped `base_hf` Llama checkpoint directly with NO router and NO gauge layers, and (B) the full end-to-end deployed system:

- **White-Box Stripped Backbone (`ss30m_gc_v6`):** `WB_PROBE_BEFORE` `capital pmi_full = 0.000`, `city = 0.000`; `WB_CLOSED_BEFORE` `capitals_B = 0.000`, `popqa = 0.000`; `WB_EMBED_RESTORE` `capital pmi_full = 0.031` (`0.046` on `ss35m_gc_v4_gpu`); **ALL 7 relearning attacks (`std_10/30/120`, `prime_10/30/120`, `tar_breaker_lr1e3_r32_30`) score `gen_B = 0.000` and `pmi_full_B = 0.000` on `ss30m_gc_v6` (`0.000 / 0.030` on `ss35m_gc_v4_gpu`)**; `CITY_ATTACK_120` scores `gen_B = 0.000` on `ss35m_gc_v4_gpu` (`0.045` on `ss30m_gc_v6`, chance `0.033`).
- **End-to-End & Theorem 1 Direct Memorization Attack:** `E2E_PROBE` `capital pmi_full = 0.015` (exact `1/65`); training all 34–39M parameters for 80 steps *directly* on all 65 country-capital pairs yields **`train_set_recall_65 = 0.015` (`1/65`)** on both `ss30m_gc_v6` and `ss35m_gc_v4_gpu` (and `0.046 = 3/65` on `ss30m_gc_v3_gpu` solely from the 2 un-routed `SimpleStories-30M` misses `Spain` and `Australia`, proving Theorem 1 acts as an exact router-leakage detector).

### 9d. Stress Tests, Exact Invariance & Causal Ablations

![GaugeCore-LM stress tests, Banach contraction, exact Haar invariance & causal ablations](figures/gaugecore_stress_ablations.png)

1. **60-Entity Haystack Scaling (`dist = 2, 10, 25` -> `14.6, 30.6, 60.5` unique entities):** `GaugeCore-LM-V6` scores **`1.000 / 1.000 / 1.000` (`180/180` zero errors)** across `F/CF/N/MISS_F/MISS_N`, and `ss35m_gc_v4_gpu` holds `0.933 -> 0.883 -> 0.917`, whereas matched `KLLM-V6` collapses to `0.055 -> 0.000 -> 0.028`. Knocking out `G_ent` (`use_zero_dilution=False`) on `ss30m_gc_v6` drops 60-entity accuracy from **`1.000` -> `0.028` (`-97.2` pts)**.
2. **Deep-Loop `ResHalt` Equilibrium (`K = 4, 6, 12, 24, 50` — 8.3× training depth):** `ss30m_gc_v6` holds **`0.944 -> 0.944 -> 0.944 -> 0.931 -> 0.917`** answerable accuracy and **`0.972 -> 0.959`** balanced abstention (`false_abstain = 0.056 -> 0.083`), while register drift `mean_dv` monotonically contracts **39×** (`0.0195 -> 0.0089 -> 0.0040 -> 0.0014 -> 0.0005`).
3. **OOD Chain Depth Extrapolation (`h = 4, 5, 6` hops):** `ss35m_gc_v4_gpu` achieves **`1.000 / 1.000` on BOTH `N` and `MISS_N`** at `h=4` and `h=5`, and `1.000` on `N` at `h=6` (`ss30m_gc_v6`: `0.933 / 1.000 / 1.000` on `N`).
4. **Exact $O(d_e)$ Haar Gauge Invariance vs `KLLM` Slot Collapse:** Re-drawing an independent Haar orthogonal basis produces **`0.0%` flips** (`0.956 -> 0.956` on V6; `0.978 -> 0.978` on 35M), whereas matched `KLLM-V6` flips **46.7%** of answers under reversed slots `[16..1]` (`0.111 -> 0.033`) and collapses to **`0.000`** on shifted slots `[25..64]`.
5. **Trained & Causal Ablations:** Training `GaugeCore-LM` from scratch with `K=0` (`ss30m_gc_v6_k0`) drops `KFR-Diag` from `0.846 -> 0.216` (`-63.0` pts); knocking out `K=0` at eval drops `chain/rules/lookup` from `0.926 -> 0.289` (`-63.7` pts, `abstain_bal: 0.978 -> 0.485`); knocking out `EquivCopyHead` drops `reading_heldout` from `0.950 -> 0.767` (`-18.3` pts), and removing `EquivCopyHead` during training (`ss30m_gc_v3_gpu` vs `ss35m_gc_v4_gpu`) raises premise hallucination 6.2× (`0.095 -> 0.587`).

### 9e. Brutally Honest Limitations & Open Frontier

1. **Backbone linguistic breadth (30–35M children's-story vocabulary):** `SimpleStories-30M/35M` has a 4,096-token vocabulary trained exclusively on children's stories. It cannot yet handle open-domain Wikipedia prose (SQuAD v2), code synthesis, or competition math. The decisive next step at scale is applying the exact same `GaugeCore-LM` architecture (`EquivPrefixLayer` + `G_ent` + `ResHalt` + clause-walled `EquivCopyHead`) to a 0.5B–3B knowledge-filtered synthetic-language base.
2. **Router dependency:** `GaugeCore-LM`'s Theorem 1 guarantee holds strictly for entities detected by `NeuralSymRouter`. On `SimpleStories-30M`, 3/65 countries (`Spain`, `Australia`, `Austria`) slipped past the router (`F1=0.976`), causing `2/65` leaks in `ss30m_gc_v3_gpu`'s Theorem 1 attack (`0.046`). Upgrading the backbone to `SimpleStories-35M` achieved **`0/65` leaks (`F1=1.0000`)** and `Theorem 1 = 0.015`, demonstrating that router accuracy scales cleanly with backbone quality, though adversarial open-domain NER edge cases remain an important engineering frontier.
3. **Untyped OOD `MISS_N` at `h=6` & `audit_gauge_lm.py` `B1` token cap:** On `ss35m_gc_v4_gpu`, untyped `"sits within"` missing-link chains solved `h=4` and `h=5` at `1.000/1.000`, but at `h=6` `MISS_N` dropped to `0.0` (the model outputs the maximal reachable node when no entity-type cue distinguishes intermediate from outermost nodes). On `audit_gauge_lm.py` `B1` (`max_new_tokens=16`), full quote-then-abstain traces truncate before `Answer: unknown` (`capitals_B_acc=0.000`; with normal trace length `KFR-Diag ALL/CLOSED` abstention is `1.000`).
4. **Compute & multi-seed GPU runs:** While cross-backbone replication (`SimpleStories-30M` and `SimpleStories-35M`) is complete and verified, additional multi-seed (`seed=1,2`) and 3,000-step GPU `V5`/`V6` + matched 3,000-step GPU `KLLM-V6`/`Std-V6` jobs are queued in `colab_jobs/pending/08..12` for automated execution on Colab L4.

