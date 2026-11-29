#!/bin/bash
# Runs EDA + the two retrieval baselines end to end.
# usage: bash run_baselines.sh [DATA_DIR] [STUDENT_ID]
set -e

DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
cd "$(dirname "$0")"

python src/eda.py --data_dir "$DATA_DIR"

python src/bm25.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
    --name bm25 --query_mode log --k1 3.0 --b 1.0

# zero-shot dense retrieval with plain BERT (GPU recommended)
python src/dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
    --model bert-base-uncased --name dense_bert_mean --query_mode mean
python src/dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
    --model bert-base-uncased --name dense_bert_concat --query_mode concat

ls -l outputs/submissions
