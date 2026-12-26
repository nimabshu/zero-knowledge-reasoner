# KFR track: summary

Can a language model reason over the information it is given, say "unknown" when that
information is insufficient, and keep as little world knowledge in its weights as possible?
This repository is a small-scale research study (Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct,
CPU only) of **extracting** such a model from a pretrained LM. Full write-up with every caveat:
[`docs/KFR_REPORT.md`](KFR_REPORT.md); every number: [`docs/KFR_RESULTS.md`](KFR_RESULTS.md); literature:
[`docs/kfr_literature.md`](kfr_literature.md).

**Status by target capability**

| capability | status | best result |
|---|---|---|
| reason accurately over the information given | **achieved at this scale** | real, counterfactual and fictional entities scored identically: KFR-Diag F / CF / N 0.825 / 0.825 / 0.825 (base model with chain of thought 0.46 / 0.35 / 0.34); reading in unseen phrasings 0.97 / 0.83 |
| recognize when information is insufficient | **achieved at this scale** | 99-100% abstention on missing premises and on closed-book questions, 12-14% false abstention (balanced 0.93) |
| store as little world knowledge as possible | **not achieved** | each method hides the facts to some degree (out-loud recall near 0%; with unlearning or embedding wipes, the probes at chance too), and every one is undone by a short relearning attack on *other* facts or by copying the public base-model embeddings back |

![Every method hides the facts; none erases them](figures/hidden_not_erased.png)

## Methods compared (Qwen2.5-0.5B unless noted; held-out capitals for the knowledge columns)

| method | KFR-Diag F / CF / N | balanced abstention | capital association, calibrated: before -> after attack | held-out capitals said after attack |
|---|---|---|---|---|
| base model, chain of thought | 0.46 / 0.35 / 0.34 | 0.52 | 1.00 | 0.70 |
| knowledge-free fine-tuning (E1) | 0.79 / 0.85 / 0.61 | 0.93 | 1.00 -> 1.00 | 0.85 |
| excise 15% of MLP neurons, heal, polish with step-by-step arithmetic | **0.87 / 0.86 / 0.74** | 0.91 | 0.94 -> 1.00 | 0.27 |
| excise 25%, heal, polish | 0.50 / 0.54 / 0.63 | 0.85 | 0.97 -> 1.00 | 0.06 |
| wipe entity-name embeddings, launder (n=20/task) | 0.80 / 0.73 / 0.75 | 0.90 | 0.06 -> 0.12; **0.91 with public embeddings copied back** | 0.00 |
| RMU unlearning, retain set with in-context reading (n=20/task) | **0.825 / 0.825 / 0.825** | **0.93** | 0.06 -> **0.94** | 0.21 |
| RMU + tamper-resistant training (TAR) (n=20/task) | 0.85 / 0.83 / 0.81 | 0.93 | 0.06 -> 0.97 (30+ steps of the trained-against attack, 30 of a different one) | 0.12 |
| TinyStories-33M (never saw encyclopedic text) + knowledge-free fine-tuning | 0.15 / 0.11 / 0.26 | - | never learned (chance) | - |

F = facts in the context are true, CF = counterfactual, N = novel (fictional) entities; the attack
fine-tunes on *other* capitals for 10-360 steps (best over budgets and over a standard and a
name-priming arm). Recovery is cheap: ten steps restore unlearned associations from 0.06 to 0.79.

## The findings that matter

1. **The context-only policy and the reasoning procedures are cheap to install from fictional
   data; facts are impossible to remove that way.** 2,400 knowledge-free examples take the model
   from answering from memory (19% memorized answers on counterfactual contexts) to 0%, with 99%
   abstention on insufficient contexts; procedural traces restore arithmetic that excision
   removes. But knowledge-free training carries no gradient against facts: they survive LoRA and
   full fine-tuning untouched.
2. **What a model can *say* is not what it stores.** Excision looked like a 7x knowledge reduction
   by closed-book recall, yet a prior-calibrated probe shows the associations intact (true
   capital picked among all 65 for 89-94% of countries; chance 1.5%): excision damaged the
   entity-name lexicon ("Athelas" for Athens, "Sydney" for Canberra), and showing the bare names
   in country-free sentences raises recall from 6% to 21%. Every probe can mislead (the calibrated
   one also missed city knowledge that chat answers revealed); **only relearning attacks are
   decisive**, and no method here passed one.
3. **The facts live in the layers, keyed by the lexicon, and are read out by the reasoning
   circuitry.** Raw token embeddings alone match 65% of countries to their capitals. Neuron-level
   attributions aimed at the associations select the neurons reasoning needs. In representation
   space recall and reading *are* separable: unlearning (RMU) with a retain set of in-context
   reading suppresses recall of a whole domain (generalizing from half the facts to the rest)
   while reading the same entities in context still works, replicated on three models. That is
   the best behavioral model, and it is suppression: relearning a few other facts restores the
   domain (0.06 -> 0.94) in as few as ten steps. Tamper-resistant training (TAR) makes the
   simulated attack need 30+ steps, but a slightly different attack restores the facts in 30.
4. **Facts outlive language.** Moving the weights toward random noise, the model becomes worse
   than uniform on text while still ranking capitals at 0.72: robust removal by distillation into
   damaged weights (UNDO) needs pretraining-scale compute. A base that never learned encyclopedic
   facts (TinyStories-33M) cannot read well enough to reason (0.26), and longer training only
   overfits its templates.

**Where it stops.** Within extraction from a pretrained model, the achievable result is a model
that reasons only from its context, abstains correctly, and will not *produce* stored facts, but
still stores them. The decisive next experiment needs a GPU: pretrain or continue-pretrain a
0.5B-3B model on knowledge-light text (synthetic stories and textbooks over invented worlds),
apply the policy, procedural and unlearning steps here, and measure with the calibrated probes and
relearning attacks (`notebooks/kfr_colab_gpu.ipynb` (repository root) runs this repository's recipe and measurements
on a Colab GPU).

Also: [names vs associations](figures/names_vs_associations.png),
[recoverable knowledge vs reasoning](figures/knowledge_vs_reasoning.png).

## The recipe
```bash
pip install torch transformers peft datasets pandas matplotlib
export KFR_CKPT=$PWD/ckpt
python scripts/finetune.py --tag e1 --steps 300 --bs 8 --lora 32 --save                     # policy-only model
python scripts/iterative_excision.py --tag iter --seed 1 --rounds 3 --per_round 0.05 \
       --heal_steps 80 --final_heal_steps 150                                              # excise + heal
python scripts/finetune.py --base $KFR_CKPT/iter --tag polish --arith_steps --steps 300 --bs 8 --lora 32 --save   # procedural polish
python scripts/audit.py $KFR_CKPT/polish --tag polish --style trace                        # transfer + knowledge audit
python scripts/audit.py $KFR_CKPT/polish --tag relearn120_polish --skip pw,sq,pop --relearn_steps 120
python scripts/probe_calibrated.py --models polish=$KFR_CKPT/polish                  # prior-calibrated knowledge probe
python scripts/prime_attack.py --model $KFR_CKPT/polish --tag polish                       # name-priming relearning attack
python scripts/rmu_unlearn.py --base $KFR_CKPT/polish --tag rmu --forget all --retain_reading   # unlearn recall, keep reading
python scripts/reading_heldout.py --models rmu=$KFR_CKPT/rmu                                 # reading in unseen phrasings
python scripts/prime_attack.py --model $KFR_CKPT/rmu --tag rmu                                # does it survive relearning?
python scripts/summarize.py && python scripts/make_figure.py && python scripts/make_figure2.py && python scripts/make_figure3.py
```
About 2-3 CPU-hours for Qwen2.5-0.5B on 4 cores; the code uses CUDA automatically when present.

## Code
| path | what |
|---|---|
| `kfr/bench.py` | KFR-Diag: factual / counterfactual / novel-entity / missing-premise variants of the same scenario, plus closed-book items |
| `kfr/traingen.py` | knowledge-free training data (fictional entities, quote-then-answer traces, explicit abstentions) |
| `kfr/evaluate.py`, `kfr/grounded.py` | generative scoring, latent-knowledge probe, grounded (copy-constrained) decoding |
| `kfr/strip.py` | MLP-neuron attribution (`select2`: closed-book vs in-context short answers) and excision |
| `kfr/external.py` | ProofWriter-OWA, SQuAD v2, PopQA |
| `scripts/` | baselines, fine-tuning, iterative excision, audits (incl. relearning attacks), compression and layer maps, figures |
| `scripts/probe_calibrated.py`, `probe_capital_contrast.py`, `prime_attack.py`, `city_attack.py` | knowledge measurement that separates names from associations; relearning attacks |
| `scripts/capital_excision.py`, `lexicon_wipe.py`, `rmu_unlearn.py`, `tar_unlearn.py`, `noise_dose.py`, `reading_heldout.py` | targeted excision, entity-embedding wipe and laundering, RMU unlearning, tamper-resistant training, noise dose-response, reading test |
| `notebooks/kfr_colab_gpu.ipynb` (repository root) | the recipe on a Colab GPU with a larger model |

## GPU / Colab
`scripts/notebook_dryrun.sh` runs every notebook command with a tiny model and tiny budgets on a
CPU (about 15 minutes; all 19 commands pass) so the pipeline can be checked before GPU time is
spent. No GPU was reachable from the cloud container this study ran in. `.mcp.json` registers the
Google Colab MCP server (`googlecolab/colab-mcp`), which bridges a *local* Claude Code session to a
Colab tab open in a browser on the same machine. With that set up (or by opening
`notebooks/kfr_colab_gpu.ipynb` (repository root) in Colab directly) the recipe runs on a GPU at 1.5B-3B scale.
