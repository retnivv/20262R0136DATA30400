#!/bin/bash
# Cross-encoder + self-attention over the candidates of a query, trained together; pilot on the laptop GPU
# (RTX 4060 Laptop, 8 GB), 2026-12-14. User question: join the GNN and the cross-encoder into one model.
# The earlier GNN checks trained a graph layer on top of frozen cross-encoder scores, on 1,660 val queries (the
# train queries are in-sample for the cross-encoder). Trained together, the layer learns from the train queries.
# Run: the bert-base cross-encoder pilot tta_shuf (pass 0) with src/probes/rerank_listattn.py --list_layers 2 and
#      nothing else changed: hybrid_c510 candidates, review chunks <= 320, hn3f negatives, review shuffle, first
#      4,000 train queries, 2 epochs, lr 2e-5 (list layer 1e-4), val top-30. About 55 min.
# Baseline on this GPU (tta_shuf pass 0): CE alone 0.6670, CE + hybrid 0.7015. Run-to-run noise at this size is
# about 1 point, so the pass mark, set before the run, is +1.0 on CE + hybrid (>= 0.7115).
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/listattn_local.sh      (PYTHON=... picks the interpreter; LAYERS=2, NAME=listattn2)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
LAYERS=${LAYERS:-2}
NAME=${NAME:-listattn$LAYERS}
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003)); time.sleep(2 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_listattn.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_listattn.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank_listattn.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

if [ ! -f $AB/cands/${NAME}_val_scores.npz ]; then
  echo "$(date '+%H:%M:%S') start $NAME (train 4,000 x 2 epochs, then val depth 30)"
  (cd src && "$PY" probes/rerank_listattn.py --data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init bert-base-uncased --max_len 512 \
      --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
      --weights 0.0 0.25 0.5 1.0 2.0 --name $NAME --no_ckpt --list_layers $LAYERS \
      --train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle --depths 30) > $AB/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
fi
grep -E "^\[val\]|chosen depth|list layer" $AB/logs/$NAME.log
echo "$(date '+%H:%M:%S') all done"
