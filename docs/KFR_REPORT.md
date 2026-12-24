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

## 2. Baselines - TODO

## 3. Knowledge-free fine-tuning (KFFT) - TODO

## 4. Grounded decoding - TODO

## 5. Knowledge stripping - TODO

## 6. What failed - TODO

## 7. Hard limits - TODO

## 8. Next steps - TODO
