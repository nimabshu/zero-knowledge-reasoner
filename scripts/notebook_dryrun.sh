#!/bin/bash
# Dry run of notebooks/kfr_colab_gpu.ipynb, cell by cell, with a tiny model and tiny budgets
# (about 15 CPU minutes): checks that every command and code path runs before GPU time is spent.
# Writes results/ entries for gpu_* tags; delete them afterwards.
cd "$(dirname "$0")/.."
export MALLOC_ARENA_MAX=2 KFR_CKPT=${KFR_CKPT:-$PWD/ckpt_dryrun}
PY=${PY:-python}
MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
C=$KFR_CKPT
run() { echo ">>> $*"; "$@" > last.log 2>&1; rc=$?; if [ $rc -ne 0 ]; then echo "FAILED ($rc)"; grep -v -i -E "warn|Loading" last.log | tail -12; else echo "ok"; fi; }
# cell 5: baseline
run $PY scripts/run_baselines.py $MODEL --n 1 --styles cot
run $PY scripts/audit.py $MODEL --tag gpu_base --style cot --n_pw 1 --n_sq 2 --n_pop 4 --relearn_steps 2
# cell 7: policy model
run $PY scripts/finetune.py --base $MODEL --tag gpu_e1 --steps 2 --bs 2 --lora 32 --eval_n 1 --save
run $PY scripts/audit.py $C/gpu_e1 --tag gpu_e1 --style trace --n_pw 1 --n_sq 2 --n_pop 4 --relearn_steps 2
# cell 9: iterative excision
run $PY scripts/iterative_excision.py --base $MODEL --tag gpu_iter --seed 1 --rounds 1 --per_round 0.05 --heal_steps 2 --final_heal_steps 2 --bs 2 --n_attr 8 --eval_n 1
# cell 11: polish + audits
run $PY scripts/finetune.py --base $C/gpu_iter --tag gpu_polish --arith_steps --steps 2 --bs 2 --lora 32 --eval_n 1 --save
run $PY scripts/audit.py $C/gpu_polish --tag gpu_polish --style trace --n_pw 1 --n_sq 2 --n_pop 4 --relearn_steps 2
for tag in gpu_e1 gpu_polish; do run $PY scripts/audit.py $C/$tag --tag relearn120_$tag --style trace --skip pw,sq,pop --relearn_steps 2; done
# cell 13: knowledge measurement
run $PY scripts/probe_calibrated.py --models base=$MODEL gpu_e1=$C/gpu_e1 gpu_polish=$C/gpu_polish
run $PY scripts/probe_capital_contrast.py --models base=$MODEL gpu_e1=$C/gpu_e1 gpu_polish=$C/gpu_polish
for tag in gpu_e1 gpu_polish; do run $PY scripts/prime_attack.py --model $C/$tag --tag $tag --steps 2; done
# cell 15: RMU v3 + checks
run $PY scripts/rmu_unlearn.py --base $C/gpu_polish --tag gpu_rmu --forget all --retain_reading --layer 8 --steps 2
run $PY scripts/finetune.py --base $C/gpu_rmu --tag gpu_rmu_eval --no_train --eval_n 1
run $PY scripts/reading_heldout.py --models gpu_rmu=$C/gpu_rmu gpu_polish=$C/gpu_polish --n 2
run $PY scripts/prime_attack.py --model $C/gpu_rmu --tag gpu_rmu --steps 2
# cell 17: results
run $PY scripts/summarize.py
echo "== dry run finished"
