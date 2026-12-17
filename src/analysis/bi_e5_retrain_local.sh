#!/bin/bash
# The e5 bi-encoder ft_e5_c510 trained again on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-17.
# Why: its checkpoint stayed on the first AWS server (access denied since 2026-12-15); only its candidates
# (outputs/cands/hybrid_e5_*.npz) were downloaded. This run makes a checkpoint for the Google Drive folder and
# shows how close a second training comes to the first (same code, same seed 42, another GPU; training uses
# bfloat16 autocast, so the weights are not expected to be bit-identical).
# The training command is the one of run_final.sh (step bi, RETRIEVER=e5) with three changes that do not touch the
# training: --out_dir outputs/re (nothing of the first run is overwritten), --eval_bs 128 (8 GB GPU), and no
# --skip_test (the exact dense top-10 of the test queries is written too). Then hybrid.py as in step hyb.
# Outputs: outputs/re/ckpt/ft_e5_c510, outputs/re/cands/hybrid_e5_{val,test,train}.npz, outputs/re/logs.
# Compare with the first run: python src/analysis/bi_e5_retrain_compare.py
# Stops the job if the GPU stays at >= 93 C for 3 minutes. Run again to continue a stopped training (--resume).
# usage: bash src/analysis/bi_e5_retrain_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=outputs/re
mkdir -p $OUT/logs
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*outputs/re*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

if [ ! -f $OUT/ckpt/ft_e5_c510/retriever.json ] || [ -f $OUT/ckpt/ft_e5_c510/in_progress ]; then
  echo "$(date '+%m-%d %H:%M:%S') start ft_e5_c510"
  "$PY" src/finetune.py --data_dir data --out_dir $OUT --student_id 2021190616 --model intfloat/e5-base \
      --loss listwise --n_neg 3 --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch \
      --query_mode chunks --c_budget 510 --grad_ckpt --eval_hybrid --resume --eval_bs 128 --name ft_e5_c510 \
      >> $OUT/logs/ft_e5_c510.log 2>&1 || { echo "$(date '+%m-%d %H:%M:%S') ft_e5_c510 failed"; exit 1; }
  echo "$(date '+%m-%d %H:%M:%S') end ft_e5_c510"
  grep -E "^\[val\]|^\[val-recall\].*(dense only|a=0.3)" $OUT/logs/ft_e5_c510.log | tail -12
fi
if [ ! -f $OUT/cands/hybrid_e5_train.npz ]; then
  echo "$(date '+%m-%d %H:%M:%S') start hybrid_e5"
  "$PY" src/hybrid.py --data_dir data --out_dir $OUT --student_id 2021190616 --ckpt $OUT/ckpt/ft_e5_c510 \
      --eval_bs 128 --name hybrid_e5 > $OUT/logs/hybrid_e5.log 2>&1 || { echo "$(date '+%m-%d %H:%M:%S') hybrid_e5 failed"; exit 1; }
  echo "$(date '+%m-%d %H:%M:%S') end hybrid_e5"
  grep -E "^\[val\]|chosen alpha" $OUT/logs/hybrid_e5.log | tail -3
fi
echo "$(date '+%m-%d %H:%M:%S') all done"
