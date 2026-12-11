#!/bin/bash
# 2-epoch pilots on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-11.
# The 1-epoch AWS pilots showed no gain for review shuffling or harder negatives, but with one epoch every
# query is seen once, so a shuffled order is never seen twice. Same setup as run_pilots.sh except 2 epochs:
#   <tag>_b2      baseline
#   <tag>_shuf2   review order shuffled each time a query is used (no review dropped)
#   <tag>_hn3f2   3 of 7 negatives from hybrid ranks 1-10, near-duplicates of the gold (title Jaccard >= 0.5) skipped
# Run-to-run noise at this scale is about 1 point of R@10 (local b vs AWS pilot_b), so only gains above that count.
# Keeps Windows and the display awake, stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/epoch2_local.sh [MODEL] [ARMS...]
#        MODEL bert-base-uncased (default) or microsoft/deberta-v3-base; PYTHON=... picks the interpreter
#        e.g. bash src/probes/epoch2_local.sh bert-base-uncased b2 shuf2
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
MODEL=${1:-bert-base-uncased}
shift || true
ARMS=${*:-"b2 shuf2 hn3f2"}
case $MODEL in *deberta*) TAG=deb; EXTRA="--grad_ckpt" ;; *) TAG=bert; EXTRA="" ;; esac
OUT=outputs/ab
mkdir -p $OUT/logs $OUT/cands
cp -n outputs/cands/hybrid_bert_train.npz outputs/cands/hybrid_bert_val.npz $OUT/cands/ 2>/dev/null
export PYTHONUNBUFFERED=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(10 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp_ep2.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp_ep2.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*rerank.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

COMMON="--data_dir ../data --out_dir ../$OUT --cands hybrid_bert --epochs 2 --train_limit 4000 --depths 30 \
        --skip_test --eval_bs 32 --log_every 100 --weights 0.0 0.5 1.0 2.0 --max_len 512 --query_mode chunks \
        --q_budget 320 --max_chunks_train 3 --no_ckpt --init $MODEL $EXTRA"
run() {  # run <name> <args...>
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  (cd src && "$PY" rerank.py $COMMON --name "$name" "$@") > $OUT/logs/$name.log 2>&1
  echo "$(date '+%H:%M:%S') end $name (exit $?)"
  grep -E "^\[val\]|chosen" $OUT/logs/$name.log | tail -5
}
names=""
for arm in $ARMS; do
  case $arm in
    b2)    run ${TAG}_b2 ;;
    shuf2) run ${TAG}_shuf2 --train_shuffle ;;
    hn3f2) run ${TAG}_hn3f2 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  names="$names ${TAG}_$arm"
done
done_names=$(for n in $names; do [ -f $OUT/cands/${n}_val_scores.npz ] && echo -n "$n "; done)
[ -n "$done_names" ] && "$PY" src/probes/ce_ab_compare.py . $OUT $done_names 2>&1 | grep -v -E "Warning|indexing errors" \
  | tee $OUT/ep2_summary_$TAG.txt
echo "$(date '+%H:%M:%S') all done"
