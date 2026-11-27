#!/bin/bash
# Fine-tuning runs on GPU (SageMaker L4). Hard negatives are mined once and cached.
# usage: bash run_finetune.sh [DATA_DIR] [STUDENT_ID]
set -e

DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
cd "$(dirname "$0")"

# main comparison: same batches / negatives, only the loss changes
for LOSS in listwise pairwise pointwise; do
    python src/finetune.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" --loss $LOSS
done

# ablation: no hard negatives, in-batch negatives only
python src/finetune.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" --loss listwise --n_neg 0

ls -l outputs/submissions
