#!/bin/bash
# Cross-encoder started from an MS MARCO reranker checkpoint instead of bert-base-uncased; pilot on the laptop GPU
# (RTX 4060 Laptop, 8 GB), 2026-12-14. TA answer of 2026-12-14 (in person, relayed by the user): MS MARCO is allowed.
# Checkpoints (model cards read 2026-12-14): both "trained on the MS Marco Passage Ranking task", no other data.
#   rr_minilm   cross-encoder/ms-marco-MiniLM-L12-v2   base microsoft/MiniLM-L12-H384-uncased, 33M parameters
#   rr_electra  cross-encoder/ms-marco-electra-base    base google/electra-base-discriminator (paper: Wikipedia +
#               BooksCorpus, replaced token detection), 110M parameters
# Run: the bert-base cross-encoder pilot tta_shuf (pass 0) with src/rerank.py --init <checkpoint> and nothing else
#      changed: hybrid_c510 candidates, review chunks <= 320, hn3f negatives, review shuffle, first 4,000 train
#      queries, 2 epochs, lr 2e-5, val top-30. The checkpoint's trained relevance head is kept (rerank.py does this
#      for any ...ForSequenceClassification checkpoint).
# Baseline on this GPU (tta_shuf pass 0): CE alone 0.6670, CE + hybrid 0.7015. Pass mark, set before the run:
#      CE + hybrid >= 0.7115 alone, or the ensemble with the baseline >= +1.0 (python src/probes/reranker_compare.py).
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/reranker_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
AB=outputs/ab
mkdir -p $AB/logs $AB/cands
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
for s in train val; do [ -f $AB/cands/hybrid_c510_$s.npz ] || cp outputs/cands/hybrid_c510_$s.npz $AB/cands/; done

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003)); time.sleep(5 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $AB/logs/gpu_temp_reranker.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $AB/logs/gpu_temp_reranker.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*--name rr_*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

run() {  # run <name> <checkpoint>
  local NAME=$1 INIT=$2
  if [ -f $AB/cands/${NAME}_val_scores.npz ]; then echo "$NAME: scores exist, skipped"; return; fi
  echo "$(date '+%H:%M:%S') start $NAME ($INIT; train 4,000 x 2 epochs, then val depth 30)"
  (cd src && "$PY" rerank.py --data_dir ../data --out_dir ../$AB --cands hybrid_c510 --init $INIT --max_len 512 \
      --query_mode chunks --q_budget 320 --max_chunks_train 3 --skip_test --eval_bs 32 --log_every 100 \
      --weights 0.0 0.25 0.5 1.0 2.0 --name $NAME --no_ckpt \
      --train_limit 4000 --epochs 2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 --train_shuffle --depths 30) > $AB/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') end $NAME (exit $?)"
  grep -E "^\[val\]|chosen depth" $AB/logs/$NAME.log
}

run rr_minilm cross-encoder/ms-marco-MiniLM-L12-v2
run rr_electra cross-encoder/ms-marco-electra-base
echo "$(date '+%H:%M:%S') all done"
