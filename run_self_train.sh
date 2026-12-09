#!/bin/bash
# Self-training with pseudo labels on the val/test reviews (GPU), the run behind the st_* Kaggle files.
# aws_one_cell.py runs this very script, so the settings below are the ones actually used.
# usage: bash run_self_train.sh [DATA_DIR] [STUDENT_ID]        (PYTHON=/path/to/python to pick an interpreter)
#
# Starts from two checkpoints of run_finetune.sh. If they are not in outputs/ckpt/ they are trained first,
# with the same settings as run_finetune.sh (~4-5 h on one L4). Self-training itself: up to ~10.5 h.
set -eo pipefail

DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs

# ---- settings
ROUNDS=3                 # up to 3 rounds; stops early when val R@10 does not improve
TARGET=0.9               # pseudo labels must be right 90% of the time on val
FINAL_DEPTHS="30 50 100" # final cross-encoder reranks this many hybrid candidates; val picks one
BI_NEG=3                 # every round's bi-encoder: listwise + 3 BM25 hard negatives, like the round-0 one

COMMON="--data_dir $DATA_DIR --student_id $STUDENT_ID"
FT="$PY src/finetune.py $COMMON --model bert-base-uncased --epochs 8 --patience 2 --eval_every_epoch --neg_source bm25"

run() {  # run <log name> <command...>: print the command, keep a log under outputs/logs/
    local name=$1; shift
    echo "\$ $*"
    "$@" 2>&1 | tee "outputs/logs/$name.log"
}

# ---- starting checkpoints (skipped when they already exist)
# round-0 bi-encoder: listwise + 3 BM25 hard negatives (its hybrid is the best: val R@10 0.6625)
if [ ! -f outputs/ckpt/ft_bert_listwise_neg3_ep8/config.json ]; then
    run ft_bert_listwise_neg3_ep8 $FT --loss listwise --n_neg 3 --name ft_bert_listwise_neg3_ep8
fi
# cross-encoder that scores every round, trained on that hybrid's candidates
if [ ! -f outputs/ckpt/rerank_bert/model.pt ]; then
    if [ ! -f outputs/cands/hybrid_bert_train.npz ]; then
        run hybrid_bert $PY src/hybrid.py $COMMON --ckpt outputs/ckpt/ft_bert_listwise_neg3_ep8 --name hybrid_bert
    fi
    run rerank_bert $PY src/rerank.py $COMMON --init bert-base-uncased --cands hybrid_bert --name rerank_bert \
        --epochs 2 --eval_every_epoch
fi

# ---- self-training (round 0 = no pseudo labels, rounds 1..ROUNDS, final cross-encoder)
run self_train $PY src/self_train.py $COMMON --rounds $ROUNDS --target $TARGET --final_depths $FINAL_DEPTHS     --bi_ckpt outputs/ckpt/ft_bert_listwise_neg3_ep8 --bi_neg $BI_NEG

ls -l outputs/submissions/*_st_* 2>/dev/null || true
