#!/bin/bash
# Small cross-encoder pilots, one change at a time against the same baseline (AWS L4, 2026-12-11).
# Every arm: first 4,000 train queries, 1 epoch, 1 gold + 7 negatives from the hybrid top-30,
# reviews packed into <= 320-token chunks (chunk scores pooled with logsumexp), val top-30 reranked.
#   pilot_b        baseline: bert-base-uncased (= local arm b, rerun here so every arm shares the GPU)
#   pilot_hn4      + 4 of the 7 negatives from hybrid ranks 1-10 (rest from 11-30)
#   pilot_shuf     + review order shuffled every time, one review left out with p = 0.3
#   pilot_clean    + markup removed (<br />, [[VIDEOID]], URLs, HTML entities)
#   pilot_deb      deberta-v3-base instead of bert-base
#   pilot_b_tta    no training: pilot_b scores val with 4 review orders, averaged
#   pilot_debL     deberta-v3-large (lr 1e-5, gradient checkpointing), the longest one, last
# Ordered by priority; a failed arm does not stop the rest. Results go to outputs/pilot/
# (logs/, cands/*_val_scores.npz, *_val_top10.json, summary.txt); only pilot_b keeps its model.
# Needs outputs/cands/hybrid_bert_{train,val}.npz (made by hybrid.py, see run_self_train.sh).
# usage: bash run_pilots.sh [DATA_DIR] [ARMS...]     e.g. bash run_pilots.sh data pilot_b pilot_hn4
#        DRY_RUN=1 bash run_pilots.sh                 prints the commands only
set -o pipefail
DATA_DIR=${1:-data}
shift || true
ARMS=${*:-"pilot_b pilot_hn4 pilot_shuf pilot_clean pilot_deb pilot_b_tta pilot_debL"}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
OUT=outputs/pilot
mkdir -p $OUT/logs $OUT/cands
for s in train val; do
  [ -f $OUT/cands/hybrid_bert_$s.npz ] || cp outputs/cands/hybrid_bert_$s.npz $OUT/cands/ || exit 1
done

COMMON="--data_dir $DATA_DIR --out_dir $OUT --cands hybrid_bert --epochs 1 --train_limit 4000 --depths 30 \
        --skip_test --log_every 100 --weights 0.0 0.5 1.0 2.0 --max_len 512 --query_mode chunks --q_budget 320 \
        --max_chunks_train 3"
BERT="--init bert-base-uncased --eval_bs 64"

run() {  # run <name> <args...>
  local name=$1; shift
  echo "$(date '+%m-%d %H:%M:%S') start $name"
  if [ -n "$DRY_RUN" ]; then echo "  $PY src/rerank.py --name $name $*"; return; fi
  "$PY" src/rerank.py --name "$name" "$@" > $OUT/logs/$name.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %H:%M:%S') end $name (exit $rc)"
  grep -E "^\[val\]|chosen" $OUT/logs/$name.log | tail -6
}

for arm in $ARMS; do
  case $arm in
    pilot_b)      run pilot_b     $COMMON $BERT ;;
    pilot_hn4)    run pilot_hn4   $COMMON $BERT --no_ckpt --neg_top 10 --neg_top_k 4 ;;
    pilot_shuf)   run pilot_shuf  $COMMON $BERT --no_ckpt --train_shuffle --drop_review_p 0.3 ;;
    pilot_clean)  run pilot_clean $COMMON $BERT --no_ckpt --clean_text ;;
    pilot_deb)    run pilot_deb   $COMMON --no_ckpt --init microsoft/deberta-v3-base --eval_bs 64 ;;
    pilot_b_tta)
      if [ -z "$DRY_RUN" ] && [ ! -f $OUT/ckpt/pilot_b/model.pt ]; then
        echo "pilot_b_tta skipped: $OUT/ckpt/pilot_b/model.pt missing (pilot_b failed?)"; continue
      fi
      # order 0 is pilot_b's own val scores: reuse them instead of scoring again
      [ -n "$DRY_RUN" ] || "$PY" -c "import numpy as np; np.save('$OUT/cands/pilot_b_tta_val_tta0.npy', np.load('$OUT/cands/pilot_b_val_scores.npz')['ce'])"
      run pilot_b_tta $COMMON $BERT --zero_shot --ckpt_in $OUT/ckpt/pilot_b/model.pt --tta 4 --tta_resume ;;
    pilot_debL)   run pilot_debL  $COMMON --no_ckpt --init microsoft/deberta-v3-large --eval_bs 32 --lr 1e-5 --grad_ckpt ;;
    *) echo "unknown arm $arm" ;;
  esac
done
[ -n "$DRY_RUN" ] && exit 0

# summary: R@10 overall and by query length, for the arms that finished
done_arms=$(for a in pilot_b pilot_hn4 pilot_shuf pilot_clean pilot_deb pilot_debL; do
  [ -f $OUT/cands/${a}_val_scores.npz ] && echo -n "$a "; done)
{
  echo "== pilots $(date '+%m-%d %H:%M') (val n=2000, top-30; CE alone / CE + hybrid) =="
  [ -n "$done_arms" ] && "$PY" src/probes/ce_ab_compare.py . $OUT $done_arms
  if [ -f $OUT/cands/pilot_b_tta_val_tta1.npy ]; then
    echo; echo "== test-time augmentation (pilot_b, review orders averaged) =="
    "$PY" src/probes/tta_compare.py . $OUT pilot_b_tta pilot_b
  fi
} 2>&1 | grep -v -E "Warning|indexing errors" | tee $OUT/summary.txt
