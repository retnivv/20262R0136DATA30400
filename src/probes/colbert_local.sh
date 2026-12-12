#!/bin/bash
# Late-interaction (ColBERT-style) reranker, small pilot on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-12.
# Question: does a third kind of scorer (token-level matching, src/colbert.py) add to cross-encoder + hybrid?
# Two cross-encoders that read the reviews differently gained ~1 point when averaged at pilot scale, while
# copies of one recipe gained little, so a scorer with a different view is the candidate. It is also the only
# new model whose test scoring takes minutes instead of hours.
# Same budget as the other pilots: bert-base-uncased, first 4,000 train queries, 3 epochs, candidates
# hybrid_c510, negatives as in the final cross-encoder (3 of 7 from ranks 1-10, near-duplicate titles skipped).
#   reviews        every review encoded alone (<= 256 tokens): nothing cut, review order does not matter
#   chunks         whole reviews packed into chunks of <= 510 tokens (as the c510 bi-encoder)
#   <arm>_sym      also the item -> reviews direction
#   <arm>_noib     own group of 8 only (no in-batch negatives)
#   <arm>_p512     item text cut at 512 tokens instead of 256
# Reported: val R@10 of the late score alone and fused with the hybrid score, depth 30 / 100.
# The scores go to outputs/colbert/cands/<name>_val_scores.npz for the ensemble check with the cross-encoders.
# Go / no-go (decided before the run): adding it to cross-encoder + hybrid must gain >= 1 point on val.
# Keeps Windows and the display awake, stops the job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/colbert_local.sh [ARMS...]      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
ARMS=${*:-"reviews"}
OUT=outputs/colbert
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
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*colbert.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

COMMON="--data_dir data --out_dir $OUT --cands_dir outputs/cands --cands hybrid_c510 --init bert-base-uncased \
        --train_limit 4000 --epochs 3 --bs 16 --group 8 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5 \
        --depths 30 100 --eval_every_epoch --grad_ckpt --no_ckpt --skip_test --log_every 25"
for arm in $ARMS; do
  name=cb_$arm
  mode=$arm; EXTRA=""
  while true; do
    case $mode in
      *_sym)  EXTRA="$EXTRA --sym"; mode=${mode%_sym} ;;
      *_noib) EXTRA="$EXTRA --in_batch 0"; mode=${mode%_noib} ;;
      *_p512) EXTRA="$EXTRA --p_max_len 512"; mode=${mode%_p512} ;;
      *) break ;;
    esac
  done
  echo "$(date '+%H:%M:%S') start $name"
  "$PY" src/colbert.py $COMMON --query_mode $mode $EXTRA --name $name > $OUT/logs/$name.log 2>&1
  echo "$(date '+%H:%M:%S') end $name (exit $?)"
  grep -E "^\[val\]" $OUT/logs/$name.log
done
{
  echo "== late interaction pilots, val n=2000 (bert-base, 4,000 train queries, 3 epochs, candidates hybrid_c510) =="
  for f in $OUT/logs/cb_*.log; do
    [ -f "$f" ] && grep -E "^\[val\]" "$f"
  done
} | tee $OUT/summary.txt
echo "$(date '+%H:%M:%S') all done"
