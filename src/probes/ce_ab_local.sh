#!/bin/bash
# Small A/B of cross-encoder inputs and models on one local GPU (RTX 4060 Laptop, 8 GB), run 2026-12-11.
# Same budget for every arm: first 4,000 train queries, 1 epoch, group 8, val top-30, no pseudo labels.
#   a) bert-base-uncased, 5 reviews concatenated, 512-token longest_first cut (the current CE input)
#   b) bert-base-uncased, reviews packed into <=320-token chunks, chunk scores pooled (logsumexp)
#   c) deberta-v3-base, concatenated, 512-token cut (model change only)
# Keeps Windows awake while it runs, logs GPU temperature every minute and stops the job if the
# GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/ce_ab_local.sh            (PYTHON=... to pick the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
mkdir -p $AB/logs $AB/cands
cp -n outputs/cands/hybrid_bert_train.npz outputs/cands/hybrid_bert_val.npz $AB/cands/ 2>/dev/null
export PYTHONUNBUFFERED=1

# keep the PC awake (display may still turn off) until this script ends
"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); time.sleep(8 * 3600)" &
AWAKE=$!
# GPU temperature log + guard
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

COMMON="--data_dir ../data --out_dir ../$AB --cands hybrid_bert --epochs 1 --train_limit 4000 --depths 30 \
        --skip_test --eval_bs 32 --log_every 100 --weights 0.0 0.5 1.0 2.0"
run() {  # run <name> <args...>
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  (cd src && "$PY" rerank.py $COMMON --name "$name" "$@") > $AB/logs/$name.log 2>&1
  echo "$(date '+%H:%M:%S') end $name (exit $?)"
}
run ab_bert_concat  --init bert-base-uncased --max_len 512 --query_mode concat --micro_q 2
run ab_bert_chunks  --init bert-base-uncased --max_len 512 --query_mode chunks --q_budget 320 --max_chunks_train 3
run ab_deb_concat   --init microsoft/deberta-v3-base --max_len 512 --query_mode concat --micro_q 1
"$PY" src/probes/ce_ab_compare.py . $AB ab_bert_concat ab_bert_chunks ab_deb_concat | tee $AB/ab_summary.txt
echo "$(date '+%H:%M:%S') all done"
