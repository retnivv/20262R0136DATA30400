#!/bin/bash
# Bi-encoder query modes, small comparison on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-11.
# The current retriever joins the 5 reviews and cuts at 384 tokens (37% of review tokens lost), and the
# cross-encoder can only rerank what the hybrid top-30 holds (val R@30 0.8115), so a retriever that reads
# every review could raise the ceiling. Same budget for every arm: bert-base-uncased, first 4,000 train
# queries, 3 epochs, batch 32, listwise loss with in-batch + 3 BM25 hard negatives, item text 256 tokens.
#   bi_concat      reviews joined, 384 tokens (the current setting, at this budget)
#   bi_mean        every review alone (256 tokens), vectors averaged (= adding up per-review scores)
#   bi_review_lse  every review alone, per-review scores pooled with logsumexp (one strong review can carry it)
#   bi_chunks      whole reviews packed into <= 320-token chunks, chunk scores pooled with logsumexp
#   <mode>_aug     optional second round, e.g. chunks_aug: the same mode trained with review augmentation
#                  (order shuffled every time, one review left out with p 0.3; for mean / review_lse the order
#                  does not matter, so only the drop acts). Run it on the winning mode after the first four.
#   <mode>_p512    optional: the same mode with the item text cut at 512 tokens instead of 256
#                  (catalog, bert tokens: 54% of items exceed 254 tokens, 70.5% of item tokens kept;
#                  at 510, 10.6% exceed and 94.5% are kept). Combines with _aug: chunks_aug_p512.
#   <mode>_shuf    review order shuffled every time, nothing dropped (chunks: also changes which reviews share a chunk)
#   <mode>_inb     in-batch negatives only (no BM25 hard negatives; the 11-29 full run was better on val that way)
#   <mode>_q512    concat only: the joined reviews cut at 512 instead of 384 tokens (47% -> 31% of queries cut)
#   <mode>_c510    chunks only: chunks of <= 510 tokens, so a query up to 510 tokens is one chunk (= concat 512)
# Reported after training: val R@1/10/30/50/100 of the dense model alone and fused with BM25
# (a z(bm25) + (1-a) z(dense), a in 0.2-0.5), the way hybrid.py builds the candidates.
# Keeps Windows and the display awake, stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/biencoder_local.sh [ARMS...]      (PYTHON=... picks the interpreter)
#        e.g. bash src/probes/biencoder_local.sh concat chunks
#             bash src/probes/biencoder_local.sh chunks_aug
#             bash src/probes/biencoder_local.sh chunks_p512
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
ARMS=${*:-"concat mean review_lse chunks"}
OUT=outputs/bi
mkdir -p $OUT/logs
export PYTHONUNBUFFERED=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(10 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*finetune.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

COMMON="--data_dir ../data --out_dir ../$OUT --model bert-base-uncased --loss listwise --n_neg 3 --neg_source bm25 \
        --train_limit 4000 --epochs 3 --bs 32 --eval_bs 128 --grad_ckpt --skip_test --eval_hybrid --no_ckpt --log_every 25 \
        --q_max_len 384 --r_max_len 256 --c_budget 320 --p_max_len 256"
for arm in $ARMS; do
  name=bi_$arm
  # suffixes, any order: _aug (shuffle + drop 0.3), _shuf (shuffle only), _p512 (item 512), _q512 (concat query 512), _c510 (chunks of 510)
  mode=$arm; EXTRA=""
  while true; do
    case $mode in
      *_aug)  EXTRA="$EXTRA --train_shuffle --drop_review_p 0.3"; mode=${mode%_aug} ;;
      *_shuf) EXTRA="$EXTRA --train_shuffle"; mode=${mode%_shuf} ;;
      *_inb)  EXTRA="$EXTRA --n_neg 0"; mode=${mode%_inb} ;;
      *_p512) EXTRA="$EXTRA --p_max_len 512"; mode=${mode%_p512} ;;
      *_q512) EXTRA="$EXTRA --q_max_len 512"; mode=${mode%_q512} ;;
      *_c510) EXTRA="$EXTRA --c_budget 510"; mode=${mode%_c510} ;;
      *) break ;;
    esac
  done
  echo "$(date '+%H:%M:%S') start $name"
  (cd src && "$PY" finetune.py $COMMON --query_mode $mode $EXTRA --name $name) > $OUT/logs/$name.log 2>&1
  echo "$(date '+%H:%M:%S') end $name (exit $?)"
  grep -E "^\[val-recall\]" $OUT/logs/$name.log | grep -E "dense only|a=0.3"
done
{
  echo "== bi-encoder query modes, val n=2000 (bert-base, 4,000 train queries, 3 epochs) =="
  for f in $OUT/logs/bi_*.log; do
    [ -f "$f" ] && grep -E "^\[val-recall\]" "$f"
  done
} | tee $OUT/summary.txt
echo "$(date '+%H:%M:%S') all done"
