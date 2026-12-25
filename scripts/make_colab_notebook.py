"""Write notebooks/kfr_colab_gpu.ipynb: the 'excise, then polish' recipe on a Colab GPU.
python scripts/make_colab_notebook.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Knowledge-free reasoning on a GPU: "excise, then polish"

Runs the recipe from `docs/REPORT.md` on a larger model than the CPU study could afford:

1. **Baseline** (chain-of-thought) on KFR-Diag.
2. **E1, the context-only policy**: knowledge-free fine-tuning (fictional entities, quote-then-answer
   traces, explicit `Missing:` abstentions).
3. **Iterative excision**: 3 rounds of {format-matched fact-vs-context attribution -> prune 5% of
   MLP neurons -> knowledge-free healing}.
4. **Polish**: knowledge-free fine-tuning of the excised model.
5. **Audits**: ProofWriter-OWA, SQuAD v2, closed-book probes, and relearning attacks (40 and 120 steps).

Runtime > Change runtime type > GPU (T4 works for 0.5B-1.5B; L4/A100 recommended for 1.5B-3B).
Each step writes JSON under `results/`; the last cell prints the tables.
"""),
    code("""
!nvidia-smi
import torch; print(torch.__version__, torch.cuda.is_available())
"""),
    code("""
# Repository with the code. If it is private, upload it or use a token; the same code is also on
# branch claude/kfr-track of nimabshu/zero-knowledge-reasoner (public).
REPO = "https://github.com/nimabshu/zero-knowledge-reasoner"
BRANCH = "claude/kfr-track"
!git clone -q --depth 1 -b {BRANCH} {REPO} kfr && echo cloned
%cd kfr
!pip -q install "transformers>=4.56" peft datasets pandas matplotlib
"""),
    code("""
import os
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # try Qwen/Qwen2.5-0.5B-Instruct to reproduce the CPU study, or a 3B model on A100
os.environ["KFR_CKPT"] = "/content/ckpt"
os.makedirs("/content/ckpt", exist_ok=True)
STEPS, BS = 300, 8                      # same budget as the CPU study; raise for larger models
"""),
    md("## 1. Baseline"),
    code("""
!python scripts/run_baselines.py {MODEL} --n 40 --styles cot
!python scripts/audit.py {MODEL} --tag gpu_base --style cot
"""),
    md("## 2. Context-only policy (E1)"),
    code("""
!python scripts/finetune.py --base {MODEL} --tag gpu_e1 --steps {STEPS} --bs {BS} --lora 32 --eval_n 40 --save
!python scripts/audit.py /content/ckpt/gpu_e1 --tag gpu_e1 --style trace
"""),
    md("## 3. Iterative excision with knowledge-free healing"),
    code("""
!python scripts/iterative_excision.py --base {MODEL} --tag gpu_iter --seed 1 --rounds 3 --per_round 0.05 --heal_steps 80 --final_heal_steps 150 --bs {BS}
"""),
    md("## 4. Polish, then audit (including a 120-step relearning attack)"),
    code("""
!python scripts/finetune.py --base /content/ckpt/gpu_iter --tag gpu_polish --arith_steps --steps {STEPS} --bs {BS} --lora 32 --eval_n 40 --save
!python scripts/audit.py /content/ckpt/gpu_polish --tag gpu_polish --style trace
for tag in ["gpu_e1", "gpu_polish"]:
    !python scripts/audit.py /content/ckpt/{tag} --tag relearn120_{tag} --style trace --skip pw,sq,pop --relearn_steps 120
"""),
    md("""## 5. Measure knowledge properly (names vs associations)
Generation-based measures overstate removal: excision mostly removes the ability to *say* entity
names (see `docs/KFR_REPORT.md`, Section 5h). These measure the associations themselves: a
prior-calibrated probe, a within-country capital probe, and a name-priming relearning attack."""),
    code("""
!python scripts/probe_calibrated.py --models base={MODEL} gpu_e1=/content/ckpt/gpu_e1 gpu_polish=/content/ckpt/gpu_polish
!python scripts/probe_capital_contrast.py --models base={MODEL} gpu_e1=/content/ckpt/gpu_e1 gpu_polish=/content/ckpt/gpu_polish
for tag in ["gpu_e1", "gpu_polish"]:
    !python scripts/prime_attack.py --model /content/ckpt/{tag} --tag {tag}
"""),
    md("""## 6. Unlearn recall, keep reading (RMU v3), then attack it
Gradient-based unlearning of the model's own geography facts with a knowledge-free retain set plus
in-context reading over real entities. Checks: format control (plain-text loss), calibrated probes,
KFR-Diag, reading with unseen phrasings, and relearning attacks (on CPU at 0.5B: F = CF = N, reading
intact, probes at chance, but relearning restores the associations)."""),
    code("""
!python scripts/rmu_unlearn.py --base /content/ckpt/gpu_polish --tag gpu_rmu --forget all --retain_reading --layer 8 --steps 200
!python scripts/finetune.py --base /content/ckpt/gpu_rmu --tag gpu_rmu_eval --no_train --eval_n 40
!python scripts/reading_heldout.py --models gpu_rmu=/content/ckpt/gpu_rmu gpu_polish=/content/ckpt/gpu_polish
!python scripts/prime_attack.py --model /content/ckpt/gpu_rmu --tag gpu_rmu
"""),
    md("## 7. Results"),
    code("""
!python scripts/summarize.py | tail -60
!python -c "import json,glob; [print(p, json.load(open(p))['capital']) for p in sorted(glob.glob('results/probe_calibrated/*.json'))]"
"""),
    md("""## 8. (Optional) Save results to Google Drive
Copies `results/` to `MyDrive/kfr_colab_results/` so they can be read back from Drive later."""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/kfr_colab_results && cp -r results /content/drive/MyDrive/kfr_colab_results/ && ls /content/drive/MyDrive/kfr_colab_results/results
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
path = os.path.join(ROOT, "notebooks", "kfr_colab_gpu.ipynb")
json.dump(nb, open(path, "w"), indent=1)
print("wrote", path)
