#!/bin/bash
# Test-time augmentation on a cross-encoder trained WITH review shuffling, local GPU (RTX 4060 Laptop, 8 GB), 2026-12-12.
# The earlier TTA check (tta_local.sh, pilot_b) used a model trained in one fixed review order: averaging
# 4 orders helped the CE alone (+1.1) but not CE + hybrid. The final recipe now trains with --train_shuffle,
# so the question is asked again on a small copy of that recipe:
#   1. train: final CE recipe (hybrid_c510 candidates, chunks <= 320, hn3f negatives, review shuffle),
#      first 4,000 train queries, 2 epochs; then score val top-30 in K review orders (pass 0 = original order)
#   2. the same model at depth 100 (the depth the full teacher picked), K2 orders
# tta_compare.py reports R@10 for single orders and for averages of 2..K orders.
# Each pass is saved when it ends; a rerun skips saved passes (--tta_resume).
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/tta_shuf_local.sh [K] [K2]      (PYTHON=... to pick the interpreter; K=6, K2=3)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
K=${1:-6}
K2=${2:-3}
NAME=tta_shuf
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(8 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_tta_shuf.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_tta_shuf.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

CE="--data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init bert-base-uncased --max_len 512 \
    --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
    --weights 0.0 0.25 0.5 1.0 2.0 --tta_resume"

if [ ! -f $AB/ckpt/$NAME/model.pt ] || [ ! -f $AB/cands/${NAME}_val_tta$((K - 1)).npy ]; then
  echo "$(date '+%H:%M:%S') start $NAME (train 4,000 x 2 epochs, then val depth 30 x $K orders)"
  if [ -f $AB/ckpt/$NAME/train_done.json ]; then TRAIN="--zero_shot --ckpt_in ../$AB/ckpt/$NAME/model.pt"
  else TRAIN="--train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle"; fi
  (cd src && "$PY" rerank.py $CE --name $NAME $TRAIN --depths 30 --tta $K) >> $AB/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
fi
TTA_CANDS=hybrid_c510 "$PY" src/probes/tta_compare.py . $AB $NAME | tee $AB/tta_shuf_summary.txt

echo "$(date '+%H:%M:%S') start ${NAME}_d100 (val depth 100 x $K2 orders)"
(cd src && "$PY" rerank.py $CE --name ${NAME}_d100 --zero_shot --ckpt_in ../$AB/ckpt/$NAME/model.pt \
    --depths 100 --tta $K2) >> $AB/logs/${NAME}_d100.log 2>&1
echo "$(date '+%H:%M:%S') end ${NAME}_d100 (exit $?)"
TTA_CANDS=hybrid_c510 "$PY" src/probes/tta_compare.py . $AB ${NAME}_d100 | tee -a $AB/tta_shuf_summary.txt
echo "$(date '+%H:%M:%S') all done"
