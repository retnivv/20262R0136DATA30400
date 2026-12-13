#!/bin/bash
# Other base-size backbones as the cross-encoder, small pilot on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-13.
# Question: is a cross-encoder with another pretraining a useful ensemble partner for bert-base-uncased?
# (Ensembles only paid off for partners of similar strength with different errors, F35; bert-large gave
#  +1.0 as a partner but costs 3-4x, F39.)
# Model card (https://huggingface.co/FacebookAI/roberta-base, read 2026-12-13): pretrained with masked language
# modeling on BookCorpus, English Wikipedia, CC-News, OpenWebText and Stories (160GB); the card names no
# downstream fine-tuning of the released weights and no Amazon / product-review data.
# google/electra-base-discriminator was considered and dropped before training (user decision, 2026-12-13): its
# card does not name the pretraining data of the released Base checkpoint.
# One change only: --init. Everything else is the bert-base pilot tta_shuf (pass 0): hybrid_c510 candidates,
# review chunks <= 320, hn3f negatives, review shuffle, first 4,000 train queries, 2 epochs, lr 2e-5, val top-30.
# Baseline on this GPU: CE alone 0.6670, CE + hybrid 0.7015 (bert-large: 0.6890 / 0.7105).
# Expected: ~20 min per epoch + ~12 min val scoring = ~1 h.
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/backbone_local.sh [MODEL:NAME ...]      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done
[ $# -eq 0 ] && set -- roberta-base:bb_roberta

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003)); time.sleep(8 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_backbone.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_backbone.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

for spec in "$@"; do
  MODEL=${spec%%:*}; NAME=${spec##*:}
  if [ -f $AB/cands/${NAME}_val_scores.npz ]; then echo "$NAME: already done, skipped"; continue; fi
  echo "$(date '+%H:%M:%S') start $NAME ($MODEL, train 4,000 x 2 epochs, then val depth 30)"
  (cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init $MODEL --max_len 512 \
      --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
      --weights 0.0 0.25 0.5 1.0 2.0 --name $NAME --no_ckpt \
      --train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle --depths 30) > $AB/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
  grep -E "^\[val\]|chosen depth" $AB/logs/$NAME.log
done
echo "$(date '+%H:%M:%S') all done"
