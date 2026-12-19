#!/bin/bash
# The learning-to-rank loss comparison of the report repeated with the bi-encoder of the final system (e5-base),
# on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-19.
# Why: the pointwise / pairwise / listwise comparison was first run with bert-base-uncased and concatenated reviews
# (384 tokens), while the final system uses intfloat/e5-base with review chunks. Here only the loss changes: the
# command is the one of src/analysis/bi_e5_retrain_local.sh (listwise, run on this laptop on 2026-12-17:
# val R@10 0.6465, Kaggle 0.68350) with --loss pointwise / pairwise. The hard negatives are the cached file of
# that run, so all three runs see the same negatives.
# Outputs: outputs/re_loss/logs/ft_e5_c510_{pointwise,pairwise}.{log,json}, *_val_top10.json, *_test_top10.json,
#          outputs/re_loss/submissions/2021190616_ft_e5_c510_{pointwise,pairwise}.csv
# Stops the job if the GPU stays at >= 93 C for 3 minutes. Run again to continue a stopped training (--resume).
# usage: bash src/analysis/bi_e5_losses_local.sh      (PYTHON=... picks the interpreter)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=outputs/re_loss
mkdir -p $OUT/logs $OUT/cache
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# reuse the hard negatives of bi_e5_retrain_local.sh if they are there; otherwise finetune.py computes them
[ -f $OUT/cache/hardneg_bm25_k3_b1_pool30.npy ] || [ ! -f outputs/re/cache/hardneg_bm25_k3_b1_pool30.npy ] \
  || cp outputs/re/cache/hardneg_bm25_k3_b1_pool30.npy $OUT/cache/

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

for LOSS in pointwise pairwise; do
  NAME=ft_e5_c510_$LOSS
  if [ -f $OUT/${NAME}_test_top10.json ]; then continue; fi
  echo "$(date '+%m-%d %H:%M:%S') start $NAME"
  "$PY" src/finetune.py --data_dir data --out_dir $OUT --student_id 2021190616 --model intfloat/e5-base \
      --loss $LOSS --n_neg 3 --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch \
      --query_mode chunks --c_budget 510 --grad_ckpt --resume --eval_bs 128 --name $NAME \
      >> $OUT/logs/$NAME.log 2>&1 || { echo "$(date '+%m-%d %H:%M:%S') $NAME failed"; exit 1; }
  echo "$(date '+%m-%d %H:%M:%S') end $NAME"
  grep -E "^\[val\]" $OUT/logs/$NAME.log | tail -9
done
echo "$(date '+%m-%d %H:%M:%S') all done"
