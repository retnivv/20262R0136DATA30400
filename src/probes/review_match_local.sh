#!/bin/bash
# Review-to-review bi-encoder (src/review_match.py) on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-12.
# Question: does a bi-encoder trained to match two review sets of the same item rank the train candidates of the
# two-case rule better than BM25 (+0.096) and the retrieval bi-encoder (+0.089 to +0.097; label-free gap of
# review_dense_probe.py)?
# Arms (same data and recipe, only the starting weights differ):
#   rm_base : starts from bert-base-uncased
#   rm_ft   : starts from the retrieval bi-encoder ft_bert_listwise_neg3_ep8 (review -> item text, from ckpt_1211_0258.zip)
#   rm_e5   : starts from intfloat/e5-base (added 2026-12-14 after the e5 bi-encoder pilot; the name must contain
#             "e5": finetune.py's Retriever adds the prefixes when the model name or checkpoint path does)
# Recipe: 18,000 train-split items, reviews split 2 + 3 at random each epoch, chunks <= 382 tokens, soft-max (lse)
# set score, in-batch negatives from the same / neighbouring category, batch 32, lr 2e-5, 3 epochs.
# --grad_ckpt is needed on 8 GB (out of memory without it); 1.45 s per step, ~14 min per epoch, peak 3.7 GB.
# After each arm: review_dense_probe.py encodes every review set with the new model (chunks, lse) and writes the
# label-free gaps and the two-case files for the teacher and the final cross-encoder. Expected ~55 min per arm.
# Keeps Windows and the display awake and stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/review_match_local.sh [ARMS...]      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
ARMS=${@:-rm_base rm_ft}
RM=outputs/rm
FIN=outputs/aws_results/results_1212_0853/outputs
mkdir -p $RM/logs $RM/subs
export PYTHONUNBUFFERED=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(6 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $RM/logs/gpu_temp.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $RM/logs/gpu_temp.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*review_match.py*' -or \$_.CommandLine -like '*review_dense_probe.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

for NAME in $ARMS; do
  case $NAME in
    rm_base) INIT=bert-base-uncased ;;
    rm_ft)   INIT=../outputs/ckpt/ft_bert_listwise_neg3_ep8 ;;
    rm_e5)   INIT=intfloat/e5-base ;;   # 2026-12-14: both review sets get e5's "query: " prefix (its symmetric-task form)
    *) echo "unknown arm $NAME"; continue ;;
  esac
  echo "$(date '+%H:%M:%S') start $NAME (init $INIT)"
  (cd src && "$PY" review_match.py --data_dir ../data --out_dir ../$RM --name $NAME --init $INIT --epochs 3 --grad_ckpt) > $RM/logs/$NAME.log 2>&1
  echo "$(date '+%H:%M:%S') trained $NAME (exit $?)"
  grep -E "^\[held-out\]|^done|peak" $RM/logs/$NAME.log
  [ -f $RM/ckpt/$NAME/model.safetensors ] || { echo "no checkpoint for $NAME"; continue; }
  "$PY" src/probes/review_dense_probe.py --out outputs --scores final_teacher --t 1.1 --ckpt $RM/ckpt/$NAME --units chunks --agg lse \
      --emb_cache $RM/emb_$NAME.npz --tag tch_$NAME --dst $RM/subs > $RM/logs/${NAME}_probe_teacher.log 2>&1
  echo "$(date '+%H:%M:%S') probe teacher $NAME (exit $?)"
  "$PY" src/probes/review_dense_probe.py --out $FIN --scores final_ce --t 1.2 --ckpt $RM/ckpt/$NAME --units chunks --agg lse \
      --emb_cache $RM/emb_$NAME.npz --tag fin_$NAME --dst $RM/subs > $RM/logs/${NAME}_probe_final.log 2>&1
  echo "$(date '+%H:%M:%S') probe final $NAME (exit $?)"
  grep -E "units per|BM25 |dense:|agree|val R@10" $RM/logs/${NAME}_probe_teacher.log
done
echo "$(date '+%H:%M:%S') all done"
