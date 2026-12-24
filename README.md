# Zero-Knowledge Reasoner (ZKR)

Research and reproducible experiments on building or extracting language models that **reason strongly over provided context**, **abstain reliably under insufficient or contradictory evidence**, and **store minimal contingent world knowledge in their weights**.

[![Open Track 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nimabshu/zero-knowledge-reasoner/blob/main/notebooks/01_pretrained_knowledge_surgery_colab.ipynb)
[![Open Track 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nimabshu/zero-knowledge-reasoner/blob/main/notebooks/02_se_elr_and_denovo_scaling_colab.ipynb)

## Overview

This repository investigates two complementary research tracks on a unified diagnostic suite that rigorously separates **reasoning**, **counterfactual override**, **pairwise minimal-ablation abstention**, **real-world knowledge-leakage traps**, **pure syntax**, and **held-out parametric knowledge storage** ($K_{\text{bits}}$):

1. **Track 1 — Extracting a Minimal-Knowledge Reasoner from Pretrained LLMs** (`src/zkr/extraction/`, `experiments/exp1_*`, `exp2_*`, `exp5_*`):
   - Layer-selective MLP attenuation & attention controls
   - LASER / Top-SVD vs. Anti-SVD spectral surgery
   - **Contrastive Knowledge-Nullspace Projection (KNP)** & **Contrastive FFN Neuron Pruning (CNP)**
   - **Twin-Worlds Equivariance**, **Ephemeral Entity Canonicalization**, & **Commit-Abstain Circuit (CAC)** activation probing
   - **Selective Weight-Decay Knowledge Flushing (SWD-Flush)** vs. Behavioral Faithfulness FT vs. Calibration-Set Unlearning (testing generalization to strictly unseen factual domains)

2. **Track 2 — De Novo Minimal-Knowledge Reasoning Architectures** (`src/zkr/denovo/`, `experiments/exp3_*`, `exp4_*`, `exp6_*`):
   - **SE-ELR-Equiv (Two-Stream $O(d_e)$-Equivariant Looped Reasoner):** Separates a closed-class structural/logical residual stream from an ephemeral orthonormal symbol-register stream with exact $O(d_e)$ group equivariance (verified to $< 10^{-6}$), **provably 0.00 bits of entity world knowledge**, geometric Gram-invariant epistemic detection (`ANSWERABLE` vs. `INSUFFICIENT` vs. `CONTRADICTION`), and recurrent-depth test-time hop extrapolation.

*(Full empirical results, figures, pruned dead ends, and honest hard-limit findings are being populated as experiments finish — see `docs/RESEARCH_AGENDA.md` and `docs/EXPERIMENT_LOG.md`.)*

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_benchmarks.py
```

### Run on Google Colab GPUs
Click either **Open in Colab** badge above to run GPU-scaled Track 1 (`Qwen2.5-1.5B/3B/7B`) or Track 2 (`SE-ELR-Equiv` + Natural-Language scaling) directly on T4/L4/A100 runtimes.
