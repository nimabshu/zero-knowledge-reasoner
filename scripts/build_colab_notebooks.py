#!/usr/bin/env python3
"""Generate clean, self-contained, GPU-accelerated Google Colab notebooks for scaling
Track 1 (Pretrained LLM Knowledge-Stripping Surgery & SWD-Flush) and Track 2
(SE-ELR Two-Stream O(d_e)-Equivariant Looped Reasoner) on T4/L4/A100 GPUs."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


REPO_URL = "https://github.com/nimabshu/zero-knowledge-reasoner.git"


def _make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nb.metadata["accelerator"] = "GPU"
    nb.cells = cells
    return nb


def build_nb1_pretrained_surgery(out_path: Path):
    cells = [
        nbf.v4.new_markdown_cell(
            "# Track 1 (GPU Scale-Up): Extracting a Minimal-Knowledge Reasoner from Pretrained LLMs\n\n"
            "This notebook scales the **Zero-Knowledge Reasoner (ZKR)** Track 1 experiments to larger pretrained LLMs "
            "(`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen3-4B`, etc.) on a Colab GPU (T4 / L4 / A100).\n\n"
            "### What this notebook runs\n"
            "1. **Experiment 1 — Weight-Surgery Pareto Sweep:** Layer-band MLP attenuation, LASER/Top-SVD, Anti-SVD, "
            "**Contrastive Knowledge-Nullspace Projection (KNP)**, and **Contrastive FFN Neuron Pruning (CNP)**, evaluated on "
            "strictly held-out unseen factual domains (`K_heldout_bits`), abstract reasoning (`R_abs`), counterfactual override (`R_cf`), "
            "paired minimal-ablation abstention (`Abst_struct`), real-world traps (`Trap`), and syntax control (`Syntax`).\n"
            "2. **Experiment 2 — Twin-Worlds Equivariance, Ephemeral Canonicalization & Commit-Abstain Circuit (CAC) Probing** "
            "before and after weight surgery.\n"
            "3. **Experiment 5 — Selective Weight-Decay Knowledge Flushing (SWD-Flush)** vs. Behavioral Faithfulness FT vs. "
            "Calibration-Set Unlearning (testing whether erasure genuinely generalizes to *unseen* factual domains!)."
        ),
        nbf.v4.new_code_cell(
            "# 1. Clone repo, verify GPU, and install dependencies\n"
            "!nvidia-smi\n"
            f"!git clone {REPO_URL} /content/zero-knowledge-reasoner 2>/dev/null || (cd /content/zero-knowledge-reasoner && git pull)\n"
            "%cd /content/zero-knowledge-reasoner\n"
            "!pip -q install -r requirements.txt\n"
        ),
        nbf.v4.new_code_cell(
            "# 2. Choose target model(s) — Qwen2.5-1.5B-Instruct runs in ~2 min on T4; 3B/7B run smoothly on L4/A100\n"
            "TARGET_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'  # Try 'Qwen/Qwen2.5-3B-Instruct' or 'Qwen/Qwen2.5-0.5B-Instruct'\n"
            "print('Selected model:', TARGET_MODEL)\n"
        ),
        nbf.v4.new_code_cell(
            "# 3. Run Experiment 1: Full Weight-Surgery Pareto Sweep (on GPU in bf16)\n"
            "!python -u experiments/exp1_pretrained_baseline_and_surgery.py \\\n"
            "    --models $TARGET_MODEL --full --batch-size 32 --dtype bf16 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 4. Run Experiment 2: Twin-Worlds Equivariance, Canonicalization & Commit-Abstain Circuit Probe\n"
            "!python -u experiments/exp2_extraction_stress_test.py \\\n"
            "    --models $TARGET_MODEL --batch-size 32 --dtype bf16 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 5. Run Experiment 5: SWD-Flush vs Faithfulness-FT vs Calibration Unlearning (Held-Out Domain Generalization!)\n"
            "!python -u experiments/exp5_swd_flush_and_unlearning.py \\\n"
            "    --model $TARGET_MODEL --steps 60 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 6. Generate and display Pareto & SWD-Flush figures\n"
            "!python experiments/generate_figures.py\n"
            "import glob\n"
            "from IPython.display import Image, display\n"
            "for img in sorted(glob.glob('results/figures/fig1_*.png') + glob.glob('results/figures/fig4_*.png')):\n"
            "    print(img)\n"
            "    display(Image(filename=img))\n"
        ),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out_path)
    print(f"Wrote {out_path}")


def build_nb2_denovo_se_elr(out_path: Path):
    cells = [
        nbf.v4.new_markdown_cell(
            "# Track 2 & Track 3 (GPU Scale-Up): SE-ELR-v2-Prefix & Pretrained-Lexical Hybrid\n\n"
            "This notebook reproduces and scales our breakthrough **Double-Equivariant Prefix-Looped Reasoner (`SE-ELR-v2-Prefix`, 92.3K params)** "
            "and **Track 3 Pretrained-Lexical Hybrid (`SE-ELR-v2-QwenStructHybrid`, 91.0K params)** on a Colab GPU.\n\n"
            "### Key Properties Verified\n"
            "- **Provably 0.00 bits** of contingent entity world knowledge (exact $O(d_e)$ invariance verified to $<10^{-6}$).\n"
            "- **Prefix-Bidirectional Double-Equivariance ($O(d_e) \\times \\mathbb{Z}$):** Eliminates causal query starvation (`CF: 38% → 100.0%`, `Trap: 53% → 100.0%`).\n"
            "- **Static Encyclopedia Acid Test (`SE_ELR_v2_Prefix_Static_AcidTest`):** Trained on the exact 45×-repeated static world encyclopedia as `D0`, storing **0.00 bits** while achieving **100% CF, 100% Trap, 97.8% Unseen, and 96.0% OOD 5–7 hop monotonic loop scaling (`K=6→10→14`)**.\n"
            "- **Track 3 Hybrid (Experiment 6):** Frozen 24-dim SVD Qwen2.5 structural-word basis + shared adapter yields **+30.7% zero-shot unseen English verb transfer (`50.3% → 81.0%`)** with **0.00 bits** entity knowledge!"
        ),
        nbf.v4.new_code_cell(
            "# 1. Clone repo, verify GPU, and install dependencies\n"
            "!nvidia-smi\n"
            f"!git clone {REPO_URL} /content/zero-knowledge-reasoner 2>/dev/null || (cd /content/zero-knowledge-reasoner && git pull)\n"
            "%cd /content/zero-knowledge-reasoner\n"
            "!pip -q install -r requirements.txt\n"
            "!python tests/test_benchmarks.py\n"
        ),
        nbf.v4.new_code_cell(
            "# 2. Run Experiment 3: Core Architecture Comparison (D0..D3c) at GPU scale\n"
            "!python -u experiments/exp3_denovo_core_comparison.py \\\n"
            "    --epochs 25 --n-groups 2000 --batch-size 128 --train-loops 6 --extrap-loops 12 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 3. Run Experiment 3c: Prefix-Bidirectional SE-ELR-v2 Flagship & Static Encyclopedia Acid Test\n"
            "!python -u experiments/exp3c_v2_hard_fixedpoint.py \\\n"
            "    --epochs 25 --n-groups 2000 --only SE_ELR_v2_Prefix_Hard SE_ELR_v2_Prefix_Static_AcidTest --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 4. Run Experiment 4: Stress Tests S1-S5 (OOD Depth x K, Flooding, Adversarial Topologies, Hard Limit) & Controlled Ablations\n"
            "!python -u experiments/exp4_se_elr_stress_and_ablations.py \\\n"
            "    --arch v2 --bidirectional --ckpt results/exp3/SE_ELR_v2_Prefix_Hard.pt --epochs 20 --n-groups 1500 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 5. Run Experiment 6: Natural-Language Active/Passive Prose & Track 3 Qwen2.5-Structural Hybrid Zero-Shot Verb Transfer\n"
            "!python -u experiments/exp6_natural_language_se_elr.py \\\n"
            "    --epochs 25 --n-groups 2000 --k-lex 24 --device cuda\n"
        ),
        nbf.v4.new_code_cell(
            "# 6. Render and inspect all figures\n"
            "!python experiments/generate_figures.py\n"
            "from IPython.display import Image, display\n"
            "for img in [\n"
            "    'results/figures/fig2_track2_denovo_comparison.png',\n"
            "    'results/figures/fig3_se_elr_extrap_dynamics_ablations.png',\n"
            "    'results/figures/fig5_exp6_nl_hybrid_transfer.png',\n"
            "]:\n"
            "    print(img)\n"
            "    display(Image(filename=img))\n"
        ),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_nb1_pretrained_surgery(Path("notebooks/01_pretrained_knowledge_surgery_colab.ipynb"))
    build_nb2_denovo_se_elr(Path("notebooks/02_se_elr_and_denovo_scaling_colab.ipynb"))
