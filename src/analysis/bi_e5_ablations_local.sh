#!/bin/bash
# Bi-encoder ablations of the report repeated with the bi-encoder of the final system (e5-base), on the laptop GPU
# (RTX 4060 Laptop, 8 GB), 2026-12-19. Queued after src/analysis/bi_e5_losses_local.sh (pointwise / pairwise).
# Why: chunked reviews and BM25 hard negatives were first chosen with bert-base-uncased (F27-F29, F31 of the
# failure log); here each is removed from the final recipe (src/analysis/bi_e5_retrain_local.sh: listwise, three
# BM25 hard negatives, review chunks of <= 510 tokens; val R@10 0.6465, Kaggle 0.68350) with everything else fixed,
# and every model is also fused with BM25 by src/hybrid.py (alpha picked on val as in the final pipeline).
#   C  ft_e5_concat384_listwise   reviews concatenated and cut at 384 tokens (no chunks)
#   D  ft_e5_c510_listwise_neg0   no BM25 hard negatives (in-batch negatives only)
#   E  hybrid_e5_zeroshot_c510    e5-base without fine-tuning, same chunks, fused with BM25
#   F  hybrid_e5_c510_{pointwise,pairwise}   the loss runs of bi_e5_losses_local.sh fused with BM25
# Outputs under outputs/re_loss (logs/, *_top10.json, submissions/2021190616_<name>.csv, cands/).
# Stops a job if the GPU stays at >= 93 C for 3 minutes; run again to continue (finished steps are skipped,
# a stopped training continues with --resume).
# usage: bash src/analysis/bi_e5_ablations_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=outputs/re_loss
mkdir -p $OUT/logs $OUT/cache
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# reuse the hard negatives of bi_e5_retrain_local.sh if they are there; otherwise finetune.py computes them
[ -f $OUT/cache/hardneg_bm25_k3_b1_pool30.npy ] || [ ! -f outputs/re/cache/hardneg_bm25_k3_b1_pool30.npy ] \
  || cp outputs/re/cache/hardneg_bm25_k3_b1_pool30.npy $OUT/cache/
ts() { date '+%m-%d %H:%M:%S'; }

# when the loss runs were started in the background with their output in outputs/re_loss_runner.log, wait for them
# (they use the same GPU); run on its own, this script starts at once
while [ -f outputs/re_loss_runner.log ] && ! grep -qE "all done|failed" outputs/re_loss_runner.log; do sleep 60; done

(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*outputs/re_loss*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

train() {  # name, extra finetune arguments
  local NAME=$1; shift
  [ -f $OUT/${NAME}_test_top10.json ] && return 0
  echo "$(ts) start $NAME"
  "$PY" src/finetune.py --data_dir data --out_dir $OUT --student_id 2021190616 --model intfloat/e5-base \
      --loss listwise --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch \
      --grad_ckpt --resume --eval_bs 128 --name $NAME "$@" \
      >> $OUT/logs/$NAME.log 2>&1 || { echo "$(ts) $NAME failed"; return 1; }
  echo "$(ts) end $NAME"; grep -E "^\[val\]" $OUT/logs/$NAME.log | tail -9
}

hybrid() {  # name, checkpoint, extra hybrid.py arguments
  local NAME=$1 CKPT=$2; shift 2
  [ -f $OUT/${NAME}_test_top10.json ] && return 0
  [ -f $CKPT/config.json ] || [ "$CKPT" = intfloat/e5-base ] || { echo "$(ts) $NAME skipped: no $CKPT"; return 1; }
  echo "$(ts) start $NAME"
  "$PY" src/hybrid.py --data_dir data --out_dir $OUT --student_id 2021190616 --ckpt $CKPT --eval_bs 128 \
      --name $NAME "$@" >> $OUT/logs/$NAME.log 2>&1 || { echo "$(ts) $NAME failed"; return 1; }
  echo "$(ts) end $NAME"; grep -E "^\[val\]" $OUT/logs/$NAME.log | tail -12
}

train ft_e5_concat384_listwise --n_neg 3 --query_mode concat --q_max_len 384 \
  && hybrid hybrid_e5_concat384 $OUT/ckpt/ft_e5_concat384_listwise
train ft_e5_c510_listwise_neg0 --n_neg 0 --query_mode chunks --c_budget 510 \
  && hybrid hybrid_e5_c510_neg0 $OUT/ckpt/ft_e5_c510_listwise_neg0
hybrid hybrid_e5_zeroshot_c510 intfloat/e5-base --prefix e5 --query_mode chunks --c_budget 510 --p_max_len 256 --tau 0.05
for LOSS in pointwise pairwise; do
  hybrid hybrid_e5_c510_$LOSS $OUT/ckpt/ft_e5_c510_$LOSS
done
# a loss run stopped by the temperature guard continues here (bi_e5_losses_local.sh skips finished runs)
if [ ! -f $OUT/ft_e5_c510_pairwise_test_top10.json ]; then
  echo "$(ts) loss runs not finished: running bi_e5_losses_local.sh again (--resume)"
  PYTHON="$PY" bash src/analysis/bi_e5_losses_local.sh
  for LOSS in pointwise pairwise; do hybrid hybrid_e5_c510_$LOSS $OUT/ckpt/ft_e5_c510_$LOSS; done
fi
echo "$(ts) all done"
touch $OUT/QUEUE_DONE
