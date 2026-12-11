#!/bin/bash
# Test-time augmentation check on one local GPU (RTX 4060 Laptop, 8 GB), 2026-12-11.
# No training: the arm-b cross-encoder of ce_ab_local.sh (bert-base, review chunks <= 320 tokens)
# scores the 2,000 val queries x top-30 in K review orders; tta_compare.py reports R@10 for
# one order vs the average of 2..K orders. Each pass is saved when it ends, so stopping early is fine:
# a rerun skips the saved passes (--tta_resume) and only scores the missing ones.
# Keeps Windows and the display awake (Modern Standby suspends jobs when the screen turns off)
# and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/tta_local.sh [K]      (PYTHON=... to pick the interpreter; K defaults to 4)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
K=${1:-4}
NAME=tta_bert_chunks
mkdir -p $AB/logs
export PYTHONUNBUFFERED=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(8 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_tta.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_tta.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

echo "$(date '+%H:%M:%S') start $NAME (K=$K)"
(cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_bert --name $NAME \
    --init bert-base-uncased --ckpt_in ../$AB/ckpt/ab_bert_chunks/model.pt --zero_shot \
    --max_len 512 --query_mode chunks --q_budget 320 --depths 30 --skip_test --eval_bs 32 \
    --weights 0.0 0.5 1.0 2.0 --tta $K --tta_resume) >> $AB/logs/$NAME.log 2>&1
echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
"$PY" src/probes/tta_compare.py . $AB $NAME ab_bert_chunks | tee $AB/tta_summary.txt
echo "$(date '+%H:%M:%S') all done"
