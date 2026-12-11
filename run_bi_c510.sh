#!/bin/bash
# Bi-encoder that reads every review (review chunks of <= 510 tokens) on the full train set, new hybrid
# candidates from it, then 2-epoch cross-encoder pilots on those candidates (AWS L4, 2026-12-11).
# Why: the laptop comparison (experiments.md "Bi-encoder query modes") found chunks of 510 tokens the best
# dense retriever that does not cut reviews (dense R@100 0.814 vs 0.790 for concat-384, +4.9 R@10 on queries
# over 700 tokens); a query up to 510 tokens is one chunk, longer ones are split and pooled with logsumexp.
#   stage bi   ft_bert_c510: finetune.py, bert-base-uncased, listwise + 3 BM25 hard negatives, batch 32, lr 2e-5
#              (as ft_bert_listwise_neg3_ep8) but --query_mode chunks --c_budget 510; up to 8 epochs, early stop
#              after 2 without val gain, best epoch kept -> outputs/ckpt/ft_bert_c510 (+ retriever.json)
#   stage hyb  hybrid_c510: hybrid.py on it (alpha on val, top-100 for train / val / test)
#              -> outputs/cands/hybrid_c510_*.npz, then val recall next to the current hybrid_bert candidates
#   stage ce   2-epoch CE pilots, as run_pilots.sh (first 4,000 train queries, review chunks <= 320, val top-30):
#                c510_b2     baseline on the new candidates
#                old_b2      the same on the current candidates (hybrid_bert): new vs old candidates end to end
#                c510_shuf2  + review order shuffled every time (nothing dropped)
#                c510_hn3f2  + 3 of 7 negatives from ranks 1-10, near-duplicate titles (Jaccard >= 0.5) skipped
# Run-to-run noise at the pilot scale is ~1 point of R@10, so only larger gains count.
# usage: bash run_bi_c510.sh [DATA_DIR] [STAGES]          STAGES: any of "bi hyb ce" (default: all three)
#        BI_SHUF=1     also shuffle the review order in bi-encoder training
#        CE_ARMS="c510_b2 old_b2"   pick CE arms (default: all four);  DRY_RUN=1 prints the commands only
set -o pipefail
DATA_DIR=${1:-data}
STAGES=${2:-"bi hyb ce"}
CE_ARMS=${CE_ARMS:-"c510_b2 old_b2 c510_shuf2 c510_hn3f2"}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "$(date '+%m-%d %H:%M:%S') start $name"
  if [ -n "$DRY_RUN" ]; then echo "  $*"; return 0; fi
  "$@" > outputs/logs/$name.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %H:%M:%S') end $name (exit $rc)"
  return $rc
}

BI=ft_bert_c510
SHUF=""; [ "${BI_SHUF:-0}" = "1" ] && SHUF="--train_shuffle"
case " $STAGES " in *" bi "*)
  step $BI "$PY" src/finetune.py --data_dir $DATA_DIR --model bert-base-uncased --loss listwise --n_neg 3 \
       --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch --query_mode chunks --c_budget 510 \
       --grad_ckpt --eval_hybrid --skip_test $SHUF --name $BI
  [ -n "$DRY_RUN" ] || grep -E "^\[val\]|^\[val-recall\].*(dense only|a=0.3)" outputs/logs/$BI.log | tail -4 ;;
esac

case " $STAGES " in *" hyb "*)
  if [ -z "$DRY_RUN" ] && [ ! -f outputs/ckpt/$BI/retriever.json ]; then
    echo "hybrid_c510 skipped: outputs/ckpt/$BI/retriever.json missing (stage bi failed?)"
  else
    step hybrid_c510 "$PY" src/hybrid.py --data_dir $DATA_DIR --ckpt outputs/ckpt/$BI --name hybrid_c510
    [ -n "$DRY_RUN" ] || "$PY" src/probes/cands_compare.py . hybrid_bert hybrid_c510 2>&1 | grep -v Warning \
      | tee outputs/logs/cands_compare_c510.txt
  fi ;;
esac

case " $STAGES " in *" ce "*)
  OUT=outputs/ep2
  mkdir -p $OUT/logs $OUT/cands
  for c in hybrid_bert hybrid_c510; do
    for s in train val; do
      [ -f outputs/cands/${c}_$s.npz ] && cp -n outputs/cands/${c}_$s.npz $OUT/cands/
    done
  done
  COMMON="--data_dir $DATA_DIR --out_dir $OUT --epochs 2 --train_limit 4000 --depths 30 --skip_test --log_every 100 \
          --weights 0.0 0.5 1.0 2.0 --max_len 512 --query_mode chunks --q_budget 320 --max_chunks_train 3 --no_ckpt \
          --init bert-base-uncased --eval_bs 64"
  names=""
  for arm in $CE_ARMS; do
    case $arm in
      c510_*) cands=hybrid_c510 ;;
      old_*)  cands=hybrid_bert ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    if [ -z "$DRY_RUN" ] && [ ! -f $OUT/cands/${cands}_val.npz ]; then
      echo "$arm skipped: $OUT/cands/${cands}_val.npz missing"; continue
    fi
    case $arm in
      *_b2)    extra="" ;;
      *_shuf2) extra="--train_shuffle" ;;
      *_hn3f2) extra="--neg_top 10 --neg_top_k 3 --neg_dedup 0.5" ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    step ep2_$arm "$PY" src/rerank.py $COMMON --cands $cands $extra --name ep2_$arm
    [ -n "$DRY_RUN" ] || grep -E "^\[val\]" outputs/logs/ep2_$arm.log | tail -5
    names="$names ep2_$arm"
  done
  [ -n "$DRY_RUN" ] && exit 0
  done_names=$(for n in $names; do [ -f $OUT/cands/${n}_val_scores.npz ] && echo -n "$n "; done)
  {
    echo "== 2-epoch CE pilots $(date '+%m-%d %H:%M') (val n=2000, top-30; CE alone / CE + hybrid) =="
    [ -n "$done_names" ] && "$PY" src/probes/ce_ab_compare.py . $OUT $done_names
    [ -f outputs/logs/cands_compare_c510.txt ] && { echo; echo "== candidates =="; cat outputs/logs/cands_compare_c510.txt; }
  } 2>&1 | grep -v -E "Warning|indexing errors" | tee $OUT/summary.txt ;;
esac
echo "$(date '+%m-%d %H:%M:%S') all done"
