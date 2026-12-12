#!/bin/bash
# bert-large-uncased as the cross-encoder, small pilot on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-12.
# Question: does a larger encoder of the same family rerank better than bert-base-uncased?
# Model card (https://huggingface.co/google-bert/bert-large-uncased, read 2026-12-12): pretrained on BookCorpus +
# English Wikipedia with MLM + NSP, the same data and objectives as bert-base-uncased; 24 layers, 1024 hidden,
# 336M parameters; the card names no downstream fine-tuning of the released weights and no Amazon data.
# One change only: --init. Everything else is the final cross-encoder recipe at pilot scale, i.e. the training
# of tta_shuf_local.sh (hybrid_c510 candidates, review chunks <= 320, hn3f negatives, review shuffle, first
# 4,000 train queries, 2 epochs, lr 2e-5, val top-30, original review order).
# Baselines with bert-base: tta_shuf pass 0 on this GPU (CE alone 0.6670, CE + hybrid 0.7015) and
# ep2_c510_hn3f2 on the L4 (0.6660 / 0.7025, no review shuffle). Run-to-run noise is ~1 point.
# --grad_ckpt is needed: without it the 8 GB card spills into shared memory (55 s per step instead of 4.8).
# Expected: ~80 min per epoch + ~35 min val scoring = ~3.3 h.
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/large_local.sh [MODEL] [NAME]      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
MODEL=${1:-bert-large-uncased}
NAME=${2:-large_hn3f_shuf2}
AB=outputs/ab
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(8 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_large.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_large.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

echo "$(date '+%H:%M:%S') start $NAME ($MODEL, train 4,000 x 2 epochs, then val depth 30)"
(cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init $MODEL --max_len 512 \
    --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
    --weights 0.0 0.25 0.5 1.0 2.0 --name $NAME --no_ckpt --grad_ckpt \
    --train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle --depths 30) > $AB/logs/$NAME.log 2>&1
echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
grep -E "^\[val\]|chosen depth" $AB/logs/$NAME.log
echo "$(date '+%H:%M:%S') all done"
