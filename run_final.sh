#!/bin/bash
# Final pipeline: 5 reviews -> top-10 item ids. GPU (one L4). The Kaggle file of the final submission is written
# to ./<id>_final.csv (a copy of outputs/submissions/<id>_best<suffix>.csv, Kaggle public 0.88588).
#
# Defaults = the submitted run (2026-12-15 / 16): RETRIEVER=e5 CE_INIT=dapt TEACHER_DEPTHS=30, file suffix _e5_dapt.
# The earlier path from bert-base-uncased only (suffix empty, best file Kaggle 0.86927 on 2026-12-13):
#   RETRIEVER=bert CE_INIT=bert TEACHER_DEPTHS="30 50 100" bash run_final.sh data <id>
#
# Four versions come out of one run (file names with the suffix; Kaggle public scores of the submitted run):
#   clean    (<id>_clean_e5_dapt.csv)    uses only the training data: no pseudo labels, no test-pool step (0.81820)
#   teacher  (<id>_teacher_e5_dapt.csv)  the same model + hubness reduction over the test pool (0.82405)
#   final    (<id>_final_e5_dapt.csv)    + pseudo labels from the unlabelled val/test reviews (a second
#                                        cross-encoder, reranks the top-100) + hubness reduction (0.85597)
#   best     (<id>_best_e5_dapt.csv)     the final model with the full two-case rule: + a review-to-review
#                                        bi-encoder and the helpful-vote / length / verified / catalog-time
#                                        signals, gate by the train-item mass (0.88588) -> ./<id>_final.csv
#   (the last three read the test reviews, never a test label)
#
#   step     what                                                                    output
#   dapt     (only with CE_INIT=dapt) bert-base-uncased pretrained one more epoch    outputs/ckpt/dapt_bert
#            on the provided text: catalog + train / test reviews, masked LM +
#            same-source pair task, no label (src/dapt_pretrain.py)
#   bi       bi-encoder ft_e5_c510: intfloat/e5-base ("query: " / "passage: "          outputs/ckpt/ft_e5_c510
#            prefixes), reviews packed into chunks of <= 510 tokens (no review is
#            cut), chunk scores pooled by logsumexp, item text <= 256 tokens; listwise
#            loss, in-batch + 3 BM25 hard negatives, up to 8 epochs, best val epoch kept
#            RETRIEVER=bert: the same from bert-base-uncased (ft_bert_c510 ->
#            candidates hybrid_c510, no _e5 in the later names)
#   hyb      hybrid = 0.3 z(BM25 k1=3 b=1) + 0.7 z(bi-encoder) (alpha on val),         outputs/cands/hybrid_e5_*.npz
#            top-100 candidates for train / val / test
#   teacher  cross-encoder on train only (= the clean version's model and the         outputs/ckpt/final_teacher<suffix>,
#            teacher of the pseudo labels), then val + test scores (top-30)          outputs/cands/final_teacher<suffix>_*_scores.npz
#   pseudo   pseudo labels from the teacher: CE and hybrid agree on rank 1,           outputs/pseudo/final_teacher<suffix>.json
#            margin >= m (m = smallest value with 90% rank-1 precision on val),
#            one query per item (src/pick_pseudo.py)
#   final    the same recipe from the same start model on train + pseudo labels,      outputs/ckpt/final_ce<suffix>, ..._scores.npz
#            val picks the rerank depth (30 / 50 / 100; the run picked 100)
#   rm       review-to-review bi-encoder rm_e5 (src/review_match.py), from              outputs/ckpt/rm_e5,
#            intfloat/e5-base: the 5 reviews of a train-split item split 2 + 3 at        outputs/cands/rm_e5_emb.npz
#            random are a positive pair, in-batch negatives from the same / neighbouring
#            category, 3 epochs; then the chunk vectors of the val / test / all train
#            review sets. No label, no test review in training. REVIEW_ENC=bert: from
#            bert-base-uncased (rm_base).
#            Independent of the other steps; only the best version reads it.
#   fuse     meta = z(CE) + w z(hybrid), then the two-case rule with the train reviews as a memory
#            (src/final_fuse.py, src/two_case.py; CPU, ~3 min; runs right after each cross-encoder): train candidates
#            get 0.5 z(review-to-review BM25) + 0.5 * the timestamp likelihood ratio against their own 5 train
#            reviews, each side becomes probabilities, the lists are merged with p = 0.5
#            clean:   teacher scores, no hubness -> <id>_clean.csv
#            teacher: teacher scores + hubness reduction tau 2, lam 0.5 -> <id>_teacher.csv (+ tau 4, no-hubness files)
#            final:   final scores + the same -> <id>_final.csv
#            best:    final scores, rule settings $BEST (below) + the rm vectors, hubness $PRIMARY -> <id>_best<suffix>.csv
#                     (skipped with a message while outputs/cands/<rm>_emb.npz is missing), copied to ./<id>_final.csv
#
# Cross-encoder recipe (teacher and final, identical): [CLS] review chunk [SEP] item text [SEP], reviews packed
# into chunks of <= 320 tokens (item gets the rest of 512), chunk scores pooled by logsumexp; listwise loss over
# 1 gold + 7 negatives from the hybrid top-30, 3 of them from ranks 1-10 with near-duplicates of the gold item
# (title Jaccard >= 0.5) skipped; reviews shuffled before packing, every time a query is used (augmentation);
# 3 epochs, lr 2e-5 with linear decay to 0 (fixed, the same for both models); val R@10 printed after every
# epoch (top-30); val then picks the rerank depth (30 / 50 / 100) and the hybrid weight w.
# Pilots behind each choice: experiments.md.
#
# Resuming: run the same command again. A step is skipped when its output is there and newer than its inputs
# (FORCE=1 redoes everything). A cross-encoder whose training finished on the same candidates / pseudo labels
# (hashes in outputs/ckpt/<name>/train_done.json) is only re-scored from its checkpoint; this is also the quick
# reproduction from the Google Drive archive (README): with its score files in place the cross-encoder steps are
# skipped and only the fusion runs (CPU); RESCORE=1 scores val + test again with the final cross-encoder's
# checkpoint and writes the review vectors again from the review encoder's checkpoint (GPU).
# pick_pseudo.py leaves an identical file untouched.
# A stop in the middle of a step loses little (RESUME=1, the default): the bi-encoder continues after its last
# finished epoch, a cross-encoder from its last saved state (every 20 minutes and after every epoch), a val / test
# scoring pass from its last saved scores (every 20 minutes); model, optimizer, schedule and random-number states
# are restored, so the run continues with the batches an uninterrupted run would have drawn. The review-to-review
# encoder (short) starts over; once its training finished (outputs/ckpt/<rm>/train_done.json) only the vectors
# are written again.
# Another machine: the extra steps "pack" / "pack_full" (not in the default STEPS) write outputs/state<names>.zip
# with what the remaining steps need (pack: candidates, finished scores, pseudo labels, logs; pack_full: also the
# checkpoint folders with the state of a stopped training). There: python src/pack_state.py unpack <zip>, then the
# same run_final.sh command.
# Time on one L4 (measured in the submitted run, experiments.md): bi 1 h 41 min, hyb 7 min, teacher 4 h 39 min
# (depth 30), final 8 h 43 min (3 epochs of ~72 min, val scoring 26 min, test scoring at depth 100 4 h 18 min),
# rm 32 min, fuse ~4 min for the four versions; dapt 41 min on an 8 GB laptop GPU (RTX 4060; not run on an L4).
# About 16.5 h in all.
#
# usage: bash run_final.sh [DATA_DIR] [STUDENT_ID] [STEPS]       STEPS default: "dapt bi hyb teacher pseudo final rm fuse"
#        RETRIEVER=e5|bert  bi-encoder start: intfloat/e5-base (default, names *_e5) or bert-base-uncased
#        CE_INIT=dapt|bert  cross-encoder start: the step-dapt model (default, names *_dapt) or bert-base-uncased
#        REVIEW_ENC=bert|e5 review-to-review encoder start (default: as RETRIEVER): rm_base or rm_e5
#        BI_SHUF=1          bi-encoder also shuffles the review order (ft_bert_c510s / hybrid_c510s, names *_s)
#        CE_EPOCHS=3 DEPTHS="30 50 100"   cross-encoder epochs, rerank depths val picks from (DEPTHS=30: fixed)
#        TEACHER_DEPTHS=30  depths of the teacher only (default 30). Its test scores are needed at rank 1-2
#                           for the pseudo labels; 30 instead of 100 saves ~3.5 h on an L4 (the clean / teacher
#                           files are then reranked at depth 30)
#        RESCORE=1          quick reproduction: score val + test again from the final cross-encoder's checkpoint
#                           and write the review vectors again, although their files are there (no training)
#        RESUME=0           start a stopped step over instead of continuing it
#        HUB="2:0.5 4:0.5"  PRIMARY=2:0.5   hubness settings of the teacher / final versions (PRIMARY=none: no hubness)
#        FUSE="..."         extra arguments for src/final_fuse.py (default: its two-case rule defaults;
#                           FUSE="--rule aug --rev_w 1.0" = the rule before 2026-12-12)
#        BEST="..."         rule settings of the best version (default: those of the final submission)
#        DRY_RUN=1          print the commands only
set -o pipefail
DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
STEPS=${3:-"dapt bi hyb teacher pseudo final rm fuse"}
PY=${PYTHON:-python}
RETRIEVER=${RETRIEVER:-e5}
CE_INIT=${CE_INIT:-dapt}
CE_EPOCHS=${CE_EPOCHS:-3}
DEPTHS=${DEPTHS:-"30 50 100"}
TEACHER_DEPTHS=${TEACHER_DEPTHS:-30}
RES=""; [ "${RESUME:-1}" = "1" ] && RES="--resume"
HUB=${HUB:-"2:0.5 4:0.5"}
PRIMARY=${PRIMARY:-2:0.5}
FUSE=${FUSE:-}
BEST=${BEST:-"--time_model mix --help_w 0.5 --len_w 0.5 --ver_w 0.5 --cat_w 1.0 --gate mass --outside 5 --zd_w 1.0"}
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs outputs/pseudo

case $RETRIEVER in
  bert) BI_MODEL=bert-base-uncased; BI=ft_bert_c510; HYB=hybrid_c510; SFX="" ;;
  e5)   BI_MODEL=intfloat/e5-base;  BI=ft_e5_c510;   HYB=hybrid_e5;   SFX="_e5" ;;
  *) echo "RETRIEVER must be bert or e5"; exit 1 ;;
esac
SHUF=""
if [ "${BI_SHUF:-0}" = "1" ]; then BI=${BI}s; HYB=${HYB}s; SHUF="--train_shuffle"; SFX="${SFX}_s"; fi
DAPT=outputs/ckpt/dapt_bert
case $CE_INIT in
  bert) INIT=bert-base-uncased ;;
  dapt) INIT=$DAPT; SFX="${SFX}_dapt" ;;
  *) echo "CE_INIT must be bert or dapt"; exit 1 ;;
esac
case ${REVIEW_ENC:-$RETRIEVER} in
  bert) RM=rm_base; RM_INIT=bert-base-uncased ;;
  e5)   RM=rm_e5;   RM_INIT=intfloat/e5-base ;;
  *) echo "REVIEW_ENC must be bert or e5"; exit 1 ;;
esac
RM_EMB=outputs/cands/${RM}_emb.npz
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

rescore() {  # rescore <step>: RESCORE=1 and the step is asked for (its outputs are written again from the checkpoint)
  [ -n "$RESCORE" ] && asked "$1" && echo "rescore $1: RESCORE=1"
}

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

CE="--data_dir $DATA_DIR --student_id $STUDENT_ID --init $INIT --cands $HYB --max_len 512
    --query_mode chunks --q_budget 320 --max_chunks_train 3 --neg_top 10 --neg_top_k 3 --neg_dedup 0.5
    --train_shuffle --epochs $CE_EPOCHS --eval_every_epoch --eval_bs 64 $RES"

sha() { [ -f "$1" ] && sha1sum "$1" | cut -c1-40; }

ce_step() {  # ce_step <name> <pseudo file or ""> <depths> [extra args]: train + score, or only score a finished checkpoint
  local name=$1 pseudo=$2 depths=$3; shift 3
  local done=outputs/ckpt/$name/train_done.json ok=""
  # finished = train_done.json exists and records the hashes of the current candidates (and pseudo labels)
  if [ -z "$FORCE" ] && [ -f $done ] && grep -q "\"$(sha outputs/cands/${HYB}_train.npz)\"" $done; then
    ok=1
    if [ -n "$pseudo" ] && ! grep -q "\"$(sha $pseudo)\"" $done; then ok=""; fi
  fi
  if [ -n "$ok" ]; then
    echo "training of $name already finished ($done) -> scoring val + test from its checkpoint"
    step $name "$PY" src/rerank.py $CE --depths $depths --name $name --zero_shot --ckpt_in outputs/ckpt/$name/model.pt
  else
    step $name "$PY" src/rerank.py $CE --depths $depths --name $name "$@"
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

# ---- domain-adaptive pretraining of the cross-encoder's start model (CE_INIT=dapt only)
if [ "$CE_INIT" = dapt ] && todo dapt $DAPT/model.safetensors; then
  step dapt_bert "$PY" src/dapt_pretrain.py --data_dir $DATA_DIR --out $DAPT --epochs 1
  [ -n "$DRY_RUN" ] || grep "^step" outputs/logs/dapt_bert.log | tail -1
fi

# ---- retrieval: bi-encoder (only needed to make the hybrid candidates) and hybrid top-100
# outputs/ckpt/$BI/in_progress marks a bi-encoder whose training was stopped (finetune.py --resume continues it)
if [ -z "$FORCE" ] && [ -f outputs/cands/${HYB}_train.npz ] && [ ! -f outputs/ckpt/$BI/retriever.json ]; then
  asked bi && echo "skip bi: its candidates outputs/cands/${HYB}_*.npz are already there (the bi-encoder only makes them)"
elif { asked bi && [ -f outputs/ckpt/$BI/in_progress ] && echo "continue bi: outputs/ckpt/$BI/in_progress is there"; } \
     || todo bi outputs/ckpt/$BI/retriever.json; then
  step $BI "$PY" src/finetune.py --data_dir $DATA_DIR --student_id $STUDENT_ID --model $BI_MODEL \
       --loss listwise --n_neg 3 --neg_source bm25 --epochs 8 --patience 2 --eval_every_epoch \
       --query_mode chunks --c_budget 510 --grad_ckpt --eval_hybrid --skip_test $SHUF $RES --name $BI
  [ -n "$DRY_RUN" ] || grep -E "^\[val\]|^\[val-recall\].*(dense only|a=0.3)" outputs/logs/$BI.log | tail -12
fi
# hybrid.py writes val, test, then train: the train file marks a finished run
if todo hyb outputs/cands/${HYB}_train.npz outputs/ckpt/$BI/retriever.json; then
  need outputs/ckpt/$BI/retriever.json
  [ -f outputs/ckpt/$BI/in_progress ] && { echo "!! outputs/ckpt/$BI is not finished (run the step bi again)"; exit 1; }
  step $HYB "$PY" src/hybrid.py --data_dir $DATA_DIR --student_id $STUDENT_ID --ckpt outputs/ckpt/$BI --name $HYB
fi

# ---- clean version: teacher cross-encoder (train only) -> <id>_clean.csv
if todo teacher outputs/cands/${TEACHER}_test_scores.npz outputs/cands/${HYB}_train.npz; then
  need outputs/cands/${HYB}_train.npz outputs/cands/${HYB}_val.npz outputs/cands/${HYB}_test.npz
  [ "$CE_INIT" = dapt ] && need $DAPT/model.safetensors
  ce_step $TEACHER "" "$TEACHER_DEPTHS"
fi
asked fuse && fuse clean$SFX $TEACHER --hub --primary none
asked fuse && fuse teacher$SFX $TEACHER --hub $HUB --primary $PRIMARY

# ---- final version: pseudo labels -> final cross-encoder (train + pseudo) -> <id>_final.csv
if todo pseudo $PSEUDO outputs/cands/${TEACHER}_test_scores.npz; then
  need outputs/cands/${TEACHER}_val_scores.npz outputs/cands/${TEACHER}_test_scores.npz
  step ${TEACHER}_pseudo "$PY" src/pick_pseudo.py --data_dir $DATA_DIR --scores $TEACHER --out $PSEUDO --target 0.9
  [ -n "$DRY_RUN" ] || grep "pseudo labels" outputs/logs/${TEACHER}_pseudo.log
fi
if rescore final || todo final outputs/cands/${FINAL}_test_scores.npz $PSEUDO; then
  need $PSEUDO
  [ "$CE_INIT" = dapt ] && need $DAPT/model.safetensors
  ce_step $FINAL $PSEUDO "$DEPTHS" --pseudo $PSEUDO
fi
asked fuse && fuse final$SFX $FINAL --hub $HUB --primary $PRIMARY

# ---- best version: review-to-review bi-encoder -> the full two-case rule on the final scores -> <id>_best.csv
if rescore rm || todo rm $RM_EMB; then
  RMA="--data_dir $DATA_DIR --name $RM --emb $RM_EMB"
  if [ -z "$FORCE" ] && [ -f outputs/ckpt/$RM/train_done.json ]; then
    echo "training of $RM already finished (outputs/ckpt/$RM/train_done.json) -> only its vectors are written"
    step $RM "$PY" src/review_match.py $RMA --encode_only
  else
    step $RM "$PY" src/review_match.py $RMA --init $RM_INIT --epochs 3 --grad_ckpt
  fi
  [ -n "$DRY_RUN" ] || grep -E "^\[held-out\]|^encoded|^review-set" outputs/logs/$RM.log
fi
if asked fuse; then
  if [ -f $RM_EMB ] || [ -n "$DRY_RUN" ]; then
    fuse best$SFX $FINAL $BEST --dense $RM_EMB --hub ${PRIMARY/none/} --primary $PRIMARY
    # the Kaggle file of the final submission (file name rule of the course: <student id>_final.csv)
    if [ -z "$DRY_RUN" ]; then
      cp outputs/submissions/${STUDENT_ID}_best$SFX.csv ${STUDENT_ID}_final.csv
      echo "final submission file: ${STUDENT_ID}_final.csv (= outputs/submissions/${STUDENT_ID}_best$SFX.csv)"
    fi
  else
    echo "skip best: $RM_EMB is missing (run the step rm first)"
  fi
fi

# ---- moving to another machine (only when asked for)
if asked pack || asked pack_full; then
  FULL=""; asked pack_full && FULL="--full"
  step pack_state "$PY" src/pack_state.py pack $FULL --out ${PACK_OUT:-outputs/state$SFX.zip} \
       --names $BI $HYB $TEACHER $FINAL $RM dapt_bert clean$SFX teacher$SFX final$SFX best$SFX
  [ -n "$DRY_RUN" ] || head -1 outputs/logs/pack_state.log
fi
echo "$(date '+%m-%d %H:%M:%S') all done"
