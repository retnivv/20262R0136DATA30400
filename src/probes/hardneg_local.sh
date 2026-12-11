#!/bin/bash
# Harder training negatives for the cross-encoder, local A/B on one GPU (RTX 4060 Laptop, 8 GB), 2026-12-11.
# Same setup as arm b of ce_ab_local.sh (bert-base, review chunks <= 320 tokens, first 4,000 train
# queries, 1 epoch, group 8, val top-30); only the negative sampling changes:
#   b       7 negatives uniform from hybrid ranks 1-30 (about 2.2 of them from ranks 1-10 on average)
#   b_hn4   4 negatives from hybrid ranks 1-10 + 3 from ranks 11-30
# Waits for a running TTA job (tta_local.sh) to finish first, keeps Windows and the display awake,
# and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/hardneg_local.sh            (PYTHON=... to pick the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
NAME=ab_bert_chunks_hn4
mkdir -p $AB/logs
export PYTHONUNBUFFERED=1

# wait while another rerank.py job holds the GPU
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' }) { exit 0 } else { exit 1 }"; do
  sleep 30
done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(8 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_hn.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_hn.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

echo "$(date '+%H:%M:%S') start $NAME"
(cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_bert --epochs 1 --train_limit 4000 \
    --depths 30 --skip_test --eval_bs 32 --log_every 100 --weights 0.0 0.5 1.0 2.0 --name $NAME \
    --init bert-base-uncased --max_len 512 --query_mode chunks --q_budget 320 --max_chunks_train 3 \
    --neg_top 10 --neg_top_k 4) > $AB/logs/$NAME.log 2>&1
echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
"$PY" src/probes/ce_ab_compare.py . $AB ab_bert_concat ab_bert_chunks $NAME | tee $AB/hn_summary.txt
echo "$(date '+%H:%M:%S') all done"
