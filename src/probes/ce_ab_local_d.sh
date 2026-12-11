#!/bin/bash
# Fourth arm of src/probes/ce_ab_local.sh, added while that run was going (2026-12-11):
#   d) deberta-v3-base + reviews packed into <=320-token chunks (logsumexp pooling)
# Same budget as a-c (first 4,000 train queries, 1 epoch, val top-30). Gradient checkpointing so
# 8 items x up to 3 chunks fit in 8 GB. Waits for ce_ab_local.sh to finish, then compares all four.
# usage: bash src/probes/ce_ab_local_d.sh            (PYTHON=... to pick the interpreter)
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
export PYTHONUNBUFFERED=1
until grep -q "all done" $AB/logs/runner.log 2>/dev/null; do sleep 60; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); time.sleep(6 * 3600)" &
AWAKE=$!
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

echo "$(date '+%H:%M:%S') start ab_deb_chunks"
(cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_bert --epochs 1 --train_limit 4000 \
   --depths 30 --skip_test --eval_bs 32 --log_every 100 --weights 0.0 0.5 1.0 2.0 --name ab_deb_chunks \
   --init microsoft/deberta-v3-base --max_len 512 --query_mode chunks --q_budget 320 --max_chunks_train 3 \
   --grad_ckpt) > $AB/logs/ab_deb_chunks.log 2>&1
echo "$(date '+%H:%M:%S') end ab_deb_chunks (exit $?)"
"$PY" src/probes/ce_ab_compare.py . $AB ab_bert_concat ab_bert_chunks ab_deb_concat ab_deb_chunks | tee $AB/ab_summary.txt
echo "$(date '+%H:%M:%S') all done (4 arms)"
