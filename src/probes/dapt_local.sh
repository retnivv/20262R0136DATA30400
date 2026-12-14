#!/bin/bash
# Domain-adaptive pretraining, small pilot on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-13.
# Question: does a cross-encoder start better from bert-base-uncased after one more epoch of its own pretraining
# tasks (masked LM + sentence pair) on the catalog text and the reviews (src/dapt_pretrain.py)?
# Step 1: pretraining, 1 epoch over 129,716 pairs (about 45 min at 0.65 s/step) -> outputs/ab/dapt_bert
# Step 2: the bert-base cross-encoder pilot tta_shuf (pass 0) with --init changed and nothing else: hybrid_c510
#         candidates, review chunks <= 320, hn3f negatives, review shuffle, first 4,000 train queries, 2 epochs,
#         lr 2e-5, val top-30 (about 1 h).
# Baseline on this GPU: CE alone 0.6670, CE + hybrid 0.7015. Run-to-run noise at this size is about 1 point, so
# the pass mark is +1.0 on CE + hybrid.
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/dapt_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
NAME=dapt_ce
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003)); time.sleep(4 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_dapt.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_dapt.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' -or \$_.CommandLine -like '*dapt_pretrain.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

if [ ! -f $AB/dapt_bert/config.json ]; then
  echo "$(date '+%H:%M:%S') start pretraining"
  "$PY" src/dapt_pretrain.py --data_dir data --out $AB/dapt_bert --epochs 1 > $AB/logs/dapt_pretrain.log 2>&1 || { echo "$(date '+%H:%M:%S') pretraining failed"; tail -5 $AB/logs/dapt_pretrain.log; exit 1; }
  echo "$(date '+%H:%M:%S') end pretraining"; grep "^step" $AB/logs/dapt_pretrain.log | tail -1
fi
if [ ! -f $AB/cands/${NAME}_val_scores.npz ]; then
  echo "$(date '+%H:%M:%S') start $NAME (train 4,000 x 2 epochs, then val depth 30)"
  (cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init ../$AB/dapt_bert --max_len 512 \
      --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
      --weights 0.0 0.25 0.5 1.0 2.0 --name $NAME --no_ckpt \
      --train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle --depths 30) > $AB/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
fi
grep -E "^\[val\]|chosen depth" $AB/logs/$NAME.log
echo "$(date '+%H:%M:%S') all done"
