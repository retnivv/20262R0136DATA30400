#!/bin/bash
# Final pipeline: 5 reviews -> top-10 item ids. GPU (one L4). Three versions come out of one run:
#   clean    (<id>_clean.csv)    uses only the training data: no pseudo labels, no test-pool step
#   teacher  (<id>_teacher.csv)  the same model + hubness reduction over the test pool (Kaggle 0.82888, the best
#                                submission as of 2026-12-12)
#   final    (<id>_final.csv)    + pseudo labels from the unlabelled val/test reviews (a second cross-encoder)
#                                + hubness reduction
#   (the last two read the test reviews, never a test label; kept apart from clean because their use of the test
#   set is a rule question for the TA)
#
#   step     what                                                                    output
#   bi       bi-encoder ft_bert_c510: bert-base-uncased, reviews packed into chunks  outputs/ckpt/ft_bert_c510
#            of <= 510 tokens (no review is cut), chunk scores pooled by logsumexp,
#            item text <= 256 tokens; listwise loss, in-batch + 3 BM25 hard negatives,
#            up to 8 epochs, best val epoch kept (as run_bi_c510.sh)
#   hyb      hybrid = 0.3 z(BM25 k1=3 b=1) + 0.7 z(bi-encoder) (alpha on val),         outputs/cands/hybrid_c510_*.npz
#            top-100 candidates for train / val / test
#   teacher  cross-encoder on train only (= the clean version's model and the         outputs/ckpt/final_teacher,
#            teacher of the pseudo labels), then val + test scores                   outputs/cands/final_teacher_*_scores.npz
#   pseudo   pseudo labels from the teacher: CE and hybrid agree on rank 1,           outputs/pseudo/final_teacher.json
#            margin >= m (m = smallest value with 90% rank-1 precision on val),
#            one query per item (src/pick_pseudo.py)
#   final    the same recipe from bert-base-uncased on train + pseudo labels          outputs/ckpt/final_ce, ..._scores.npz
#   fuse     meta = z(CE) + w z(hybrid), then the two-case rule with the train reviews as a memory
#            (src/final_fuse.py, src/two_case.py; CPU, ~3 min; runs right after each cross-encoder): train candidates
#            get 0.5 z(review-to-review BM25) + 0.5 * the timestamp likelihood ratio against their own 5 train
#            reviews, each side becomes probabilities, the lists are merged with p = 0.5
#            clean:   teacher scores, no hubness -> <id>_clean.csv
#            teacher: teacher scores + hubness reduction tau 2, lam 0.5 -> <id>_teacher.csv (+ tau 4, no-hubness files)
#            final:   final scores + the same -> <id>_final.csv
#
# Cross-encoder recipe (teacher and final, identical): [CLS] review chunk [SEP] item text [SEP], reviews packed
# into chunks of <= 320 tokens (item gets the rest of 512), chunk scores pooled by logsumexp; listwise loss over
# 1 gold + 7 negatives from the hybrid top-30, 3 of them from ranks 1-10 with near-duplicates of the gold item
# (title Jaccard >= 0.5) skipped; reviews shuffled before packing, every time a query is used (augmentation);
# 3 epochs, lr 2e-5 with linear decay to 0 (fixed, the same for both models); val R@10 printed after every
# epoch (top-30); val then picks the rerank depth (30 / 50 / 100) and the hybrid weight w.
# Pilots behind each choice: experiments.md.
#
# Resuming: a step is skipped when its output is there and newer than its inputs (FORCE=1 redoes everything).
# A cross-encoder whose training finished on the same candidates / pseudo labels (hashes in
# outputs/ckpt/<name>/train_done.json) is only re-scored from its checkpoint; this is also the quick
# reproduction from the Google Drive checkpoints (README). pick_pseudo.py leaves an identical file untouched.
# A stop in the middle of training restarts that cross-encoder.
# Time on one L4 (estimates from the pilots): bi ~1.5 h, hyb ~10 min; teacher ~3 h training + ~40 min val
# + test at the depth val picks (30: ~1.3 h, 50: ~2.2 h, 100: ~4.3 h); final ~3.3 h + ~40 min + the same;
# fuse ~2 min each. Both cross-encoders: ~10 h (both pick 30) to ~16 h (both pick 100).
#
# usage: bash run_final.sh [DATA_DIR] [STUDENT_ID] [STEPS]       STEPS default: "bi hyb teacher pseudo final fuse"
#        BI_SHUF=1          bi-encoder also shuffles the review order (ft_bert_c510s / hybrid_c510s, names *_s)
#        CE_EPOCHS=3 DEPTHS="30 50 100"   cross-encoder epochs, rerank depths val picks from (DEPTHS=30: fixed)
#        HUB="2:0.5 4:0.5"  PRIMARY=2:0.5   hubness settings of the teacher / final versions (PRIMARY=none: no hubness)
#        FUSE="..."         extra arguments for src/final_fuse.py (default: its two-case rule defaults;
#                           FUSE="--rule aug --rev_w 1.0" = the rule before 2026-12-12)
#        DRY_RUN=1          print the commands only
set -o pipefail
DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
STEPS=${3:-"bi hyb teacher pseudo final fuse"}
PY=${PYTHON:-python}
CE_EPOCHS=${CE_EPOCHS:-3}
DEPTHS=${DEPTHS:-"30 50 100"}
HUB=${HUB:-"2:0.5 4:0.5"}
PRIMARY=${PRIMARY:-2:0.5}
FUSE=${FUSE:-}
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs outputs/pseudo

BI=ft_bert_c510; HYB=hybrid_c510; SHUF=""; SFX=""
if [ "${BI_SHUF:-0}" = "1" ]; then BI=ft_bert_c510s; HYB=hybrid_c510s; SHUF="--train_shuffle"; SFX="_s"; fi
TEACHER=final_teacher$SFX; FINAL=final_ce$SFX
PSEUDO=outputs/pseudo/$TEACHER.json

step() {  # step <log name> <command...>: run it, keep a log, stop the pipeline if it fails
  local name=$1; shift
  echo "$(date '+%m-%d %H:%M:%S') start $name"
  if [ -n "$DRY_RUN" ]; then echo "  $*"; return 0; fi
  "$@" > outputs/logs/$name.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %H:%M:%S') end $name (exit $rc)"
  [ $rc -eq 0 ] || { echo "!! $name failed, see outputs/logs/$name.log"; tail -20 outputs/logs/$name.log; exit $rc; }
}

asked() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }

todo() {  # todo <step> <output> [inputs...]: asked for, and the output is missing or older than an input (or FORCE)
  asked "$1" || return 1
  local name=$1 o=$2; shift 2
  [ -n "$FORCE" ] && return 0
  [ -f "$o" ] || return 0
  local i; for i in "$@"; do
    if [ "$i" -nt "$o" ]; then echo "redo $name: $i is newer than $o"; return 0; fi
  done
  echo "skip $name: $o already there"; return 1
}

need() {  # need <file...>: stop with a message if an input is missing
  [ -n "$DRY_RUN" ] && return 0
  local f; for f in "$@"; do [ -f "$f" ] || { echo "!! missing $f (run the step that makes it first)"; exit 1; }; done
}

CE="--data_dir $DATA_DIR --student_id $STUDENT_ID --init bert-base-uncased --cands $HYB --max_len 512
    --query_mode chunks --q_budget 320 --max_chunks_train 3 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5
    --train_shuffle --epochs $CE_EPOCHS --eval_every_epoch --depths $DEPTHS --eval_bs 64"

sha() { [ -f "$1" ] && sha1sum "$1" | cut -c1-40; }

ce_step() {  # ce_step <name> <pseudo file or ""> [extra args]: train + score, or only score a finished checkpoint
  local name=$1 pseudo=$2; shift 2
  local done=outputs/ckpt/$name/train_done.json ok=""
  # finished = train_done.json exists and records the hashes of the current candidates (and pseudo labels)
  if [ -z "$FORCE" ] && [ -f $done ] && grep -q "\"$(sha outputs/cands/${HYB}_train.npz)\"" $done; then
    ok=1
    if [ -n "$pseudo" ] && ! grep -q "\"$(sha $pseudo)\"" $done; then ok=""; fi
  fi
  if [ -n "$ok" ]; then
    echo "training of $name already finished ($done) -> scoring val + test from its checkpoint"
    step $name "$PY" src/rerank.py $CE --name $name --zero_shot --ckpt_in outputs/ckpt/$name/model.pt
  else
    step $name "$PY" src/rerank.py $CE --name $name "$@"
  fi
  [ -n "$DRY_RUN" ] || grep -E "^\[val\]|^chosen|^pseudo" outputs/logs/$name.log
}

fuse() {  # fuse <tag> <scores name> [final_fuse.py args]
  local tag=$1 scores=$2; shift 2
  need outputs/cands/${scores}_val_scores.npz outputs/cands/${scores}_test_scores.npz
  step ${tag}_fuse "$PY" src/final_fuse.py --data_dir $DATA_DIR --student_id $STUDENT_ID --scores $scores \
       --tag $tag $FUSE "$@"
  [ -n "$DRY_RUN" ] || grep -v Warning outputs/logs/${tag}_fuse.log
}

# ---- retrieval: bi-encoder (only needed to make the hybrid candidates) and hybrid top-100
if [ -z "$FORCE" ] && [ -f outputs/cands/${HYB}_train.npz ] && [ ! -f outputs/ckpt/$BI/retriever.json ]; then
  asked bi && echo "skip bi: its candidates outputs/cands/${HYB}_*.npz are already there (the bi-encoder only makes them)"
elif todo bi outputs/ckpt/$BI/retriever.json; then
  step $BI "$PY" src/finetune.py --data_dir $DATA_DIR --student_id $STUDENT_ID --model bert-base-uncased \
       --loss listwise --n_neg 3 --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch \
       --query_mode chunks --c_budget 510 --grad_ckpt --eval_hybrid --skip_test $SHUF --name $BI
fi
# hybrid.py writes val, test, then train: the train file marks a finished run
if todo hyb outputs/cands/${HYB}_train.npz outputs/ckpt/$BI/retriever.json; then
  need outputs/ckpt/$BI/retriever.json
  step $HYB "$PY" src/hybrid.py --data_dir $DATA_DIR --student_id $STUDENT_ID --ckpt outputs/ckpt/$BI --name $HYB
fi

# ---- clean version: teacher cross-encoder (train only) -> <id>_clean.csv
if todo teacher outputs/cands/${TEACHER}_test_scores.npz outputs/cands/${HYB}_train.npz; then
  need outputs/cands/${HYB}_train.npz outputs/cands/${HYB}_val.npz outputs/cands/${HYB}_test.npz
  ce_step $TEACHER ""
fi
asked fuse && fuse clean$SFX $TEACHER --hub --primary none
asked fuse && fuse teacher$SFX $TEACHER --hub $HUB --primary $PRIMARY

# ---- final version: pseudo labels -> final cross-encoder (train + pseudo) -> <id>_final.csv
if todo pseudo $PSEUDO outputs/cands/${TEACHER}_test_scores.npz; then
  need outputs/cands/${TEACHER}_val_scores.npz outputs/cands/${TEACHER}_test_scores.npz
  step ${TEACHER}_pseudo "$PY" src/pick_pseudo.py --data_dir $DATA_DIR --scores $TEACHER --out $PSEUDO --target 0.9
  [ -n "$DRY_RUN" ] || grep "pseudo labels" outputs/logs/${TEACHER}_pseudo.log
fi
if todo final outputs/cands/${FINAL}_test_scores.npz $PSEUDO; then
  need $PSEUDO
  ce_step $FINAL $PSEUDO --pseudo $PSEUDO
fi
asked fuse && fuse final$SFX $FINAL --hub $HUB --primary $PRIMARY
echo "$(date '+%m-%d %H:%M:%S') all done"
