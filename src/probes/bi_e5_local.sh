#!/bin/bash
# Bi-encoder started from intfloat/e5-base (v1) instead of bert-base-uncased; pilot on the laptop GPU
# (RTX 4060 Laptop, 8 GB), 2026-12-14. TA answer of 2026-12-14 (in person, relayed by the user): MS MARCO is allowed,
# also as part of the E5 training data. E5 paper (arXiv 2212.03533): start bert-base-uncased; contrastive
# pre-training on CCPairs (Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, ...); fine-tuning on
# MS MARCO passage ranking, NQ and NLI. No Amazon training source is named. e5-base-v2 stays banned.
# Arms, all in the budget of the bi-encoder pilot bi_chunks_c510 of src/probes/biencoder_local.sh (first 4,000 train
# queries, 3 epochs, batch 32, listwise loss with in-batch + 3 BM25 hard negatives, review chunks <= 510 tokens, item
# text 256 tokens, lr 2e-5), run through src/probes/bi_scores_finetune.py (= src/finetune.py + the val score matrix):
#   bi_e5v1_c510       --model intfloat/e5-base ("query: " / "passage: " prefixes, set by finetune.py)
#   bi_bert_c510_sc    --model bert-base-uncased: bi_chunks_c510 again, to have its score matrix for the fusion
# and, without training (src/dense.py, 5 reviews joined, 256 tokens, as the zero-shot rows of experiments.md):
#   dense_e5v1_concat  intfloat/e5-base zero-shot
# Baseline (outputs/bi/summary.txt, bi_chunks_c510): dense R@10 0.4255 / R@100 0.8140, hybrid a=0.3 0.6145 / 0.9160.
# Pass mark, set before the run: hybrid R@100 >= 0.9260 (+1.0) for BM25 + e5, or for BM25 + BERT + e5
# (python src/probes/bi_e5_compare.py).
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/bi_e5_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=outputs/bi
mkdir -p $OUT/logs $OUT/cache
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003)); time.sleep(4 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp_e5.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp_e5.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*bi_scores_finetune.py*' -or \$_.CommandLine -like '*dense.py*dense_e5v1*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

COMMON="--data_dir ../data --out_dir ../$OUT --loss listwise --n_neg 3 --neg_source bm25 \
        --train_limit 4000 --epochs 3 --bs 32 --eval_bs 128 --grad_ckpt --skip_test --eval_hybrid --no_ckpt --log_every 25 \
        --q_max_len 384 --r_max_len 256 --c_budget 510 --p_max_len 256 --query_mode chunks"

run() {  # run <name> <model>
  local NAME=$1 MODEL=$2
  if [ -f $OUT/cache/${NAME}_val_dense.npy ]; then echo "$NAME: scores exist, skipped"; return; fi
  echo "$(date '+%H:%M:%S') start $NAME ($MODEL)"
  (cd src && "$PY" probes/bi_scores_finetune.py $COMMON --model $MODEL --name $NAME) > $OUT/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
  grep -E "^\[val-recall\]" $OUT/logs/$NAME.log | grep -E "dense only|a=0.3"
}

run bi_e5v1_c510 intfloat/e5-base
run bi_bert_c510_sc bert-base-uncased
if [ ! -f $OUT/dense_e5v1_concat_val_top10.json ]; then
  echo "$(date '+%H:%M:%S') start dense_e5v1_concat (zero-shot)"
  (cd src && "$PY" dense.py --data_dir ../data --out_dir ../$OUT --model intfloat/e5-base --query_mode concat \
      --max_len 256 --skip_test --name dense_e5v1_concat) > $OUT/logs/dense_e5v1_concat.log 2>&1
  echo "$(date '+%H:%M:%S') end dense_e5v1_concat (exit $?)"
  tail -3 $OUT/logs/dense_e5v1_concat.log
fi
echo "$(date '+%H:%M:%S') all done"
