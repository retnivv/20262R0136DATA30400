#!/bin/bash
# Fine-tuning bert-base-uncased with learning-to-rank (GPU). BM25 hard negatives are mined once and cached.
# usage: bash run_finetune.sh [DATA_DIR] [STUDENT_ID]
set -e

DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
cd "$(dirname "$0")"
FT="python src/finetune.py --data_dir $DATA_DIR --student_id $STUDENT_ID --model bert-base-uncased --epochs 4 --eval_every_epoch"

# main comparison: same batches / negatives, only the loss changes
for LOSS in listwise pairwise pointwise; do
    $FT --loss $LOSS --n_neg 3 --neg_source bm25 --name ft_bert_${LOSS}_neg3_ep4
done

# ablation: no hard negatives, in-batch negatives only
$FT --loss listwise --n_neg 0 --name ft_bert_listwise_neg0_ep4

# hybrid with BM25, then cross-encoder reranking of the hybrid top-30
python src/hybrid.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" --ckpt outputs/ckpt/ft_bert_listwise_neg3_ep4
python src/rerank.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" --init bert-base-uncased --epochs 2 --eval_every_epoch

ls -l outputs/submissions
