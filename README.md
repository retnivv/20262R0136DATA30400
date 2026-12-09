# 20262R0136DATA30400

DATA304 (2026 Fall) final project: match a group of 5 reviews to the product they describe, out of a 50,000-item catalog. Metric is Recall@10.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The provided dataset is in the repo, gzip-compressed (63 MB instead of 191 MB), and is read as is; nothing to download or unpack:

```
data/
  catalog.json.gz
  train_gold.json.gz
  test_queries.json.gz
  category_taxonomy.txt
```

`--data_dir` (default `data`) can point to another folder; a plain `catalog.json` there is used before `catalog.json.gz`. The `.gz` files are byte-for-byte the provided JSON files (`gzip -dc data/catalog.json.gz | cmp - catalog.json`).

## Run

Everything at once:

```bash
bash run_baselines.sh data              # student ID defaults to 2021190616
```

Or step by step:

```bash
python src/eda.py --data_dir data                       # stats -> outputs/eda_stats.json, plots -> figures/
python src/bm25.py --data_dir data --query_mode log --k1 3.0 --b 1.0
python src/dense.py --data_dir data --query_mode mean   # zero-shot bert-base-uncased, GPU recommended
```

Each retrieval script prints Recall@1/@10 on a fixed 2,000-query validation split taken from `train_gold.json` (seed 42), then writes
- `outputs/submissions/<studentID>_<name>.csv` : Kaggle submission (`query_id,item_id_1,...,item_id_10`)
- `outputs/<name>_{val,test}_top10.json` : top-10 lists kept for error analysis

`python src/dense.py ... --limit 100` runs on a tiny subset to check the code on CPU.

### Fine-tuning with learning-to-rank

```bash
bash run_finetune.sh data               # all losses + ablation (GPU)
python src/finetune.py --data_dir data --loss listwise   # single run
```

`src/finetune.py` fine-tunes `bert-base-uncased` on the train pairs (val split excluded). Batches hold each query's gold item, the other queries' gold items (in-batch negatives) and `--n_neg` hard negatives sampled from the top-30 wrong items of BM25 (`--neg_source bm25`, default; plain BERT cannot search before training, so its own top items would be close to random). `--loss` picks the objective:

| loss | objective |
|---|---|
| `pointwise` | BCE on every (query, item) score, gold = 1, negatives = 0 |
| `pairwise` | hinge: gold score must exceed each negative by `--margin` |
| `listwise` | InfoNCE: softmax over gold + negatives with temperature `--tau` |

`--patience N` turns on early stopping: val Recall@10 is checked after every epoch, training stops after N epochs without improvement, and the best epoch is the one saved to `outputs/ckpt/<name>/` and used for the test predictions (`run_finetune.sh` uses up to 8 epochs, patience 2). Mined negatives go to `outputs/cache/`.

### Hybrid retrieval and cross-encoder reranking

```bash
python src/hybrid.py --data_dir data --ckpt outputs/ckpt/ft_bert_listwise_neg3_ep8   # BM25 + fine-tuned BERT
python src/rerank.py --data_dir data --epochs 2 --eval_every_epoch                   # BERT cross-encoder on the top-30
```

`hybrid.py` mixes per-query z-scores of BM25 and the fine-tuned BERT (`alpha` picked on val) and saves the top-100 candidates of every train / val / test query to `outputs/cands/`. `rerank.py` trains a cross-encoder (bert-base-uncased + linear head on the pooled [CLS] output, listwise loss over 1 gold + 7 hybrid negatives) and rescores the top-30 candidates; the final score is `z(ce) + w * z(hybrid)` with `w` picked on val.

`--init` also accepts a ready-made reranker checkpoint (its trained relevance head is kept, `--zero_shot` skips training). No such checkpoint is used in the reported results: the candidates we found were trained on MS MARCO, which is on hold until the TA confirms it (see "Pretrained models").

### Self-training with pseudo labels

```bash
python src/pseudo_label_analysis.py --data_dir data            # precision vs coverage of confident predictions (CPU)
bash run_self_train.sh data                                     # GPU; exact settings of the submitted run
```

`self_train.py` gives confident val/test queries a pseudo label (the rank-1 item, kept only when the cross-encoder alone and the hybrid alone agree on it, its margin over rank 2 reaches the smallest value with >= 90% precision on val, and no more confident query picked the same item), retrains the bi-encoder from `bert-base-uncased` on train + pseudo pairs, rebuilds the hybrid and rescores with the cross-encoder. It repeats up to `--rounds` times, re-picking the pseudo set from scratch each round, and stops when val Recall@10 stops improving. Finally the cross-encoder is retrained on train + the best round's pseudo set, comparing rerank depths 30, 50 and 100 on val. Val queries are treated exactly like test queries, so val Recall@10 reflects the effect on test. Every bi-encoder is listwise with 3 BM25 hard negatives (`--bi_neg 3`). It starts from `outputs/ckpt/ft_bert_listwise_neg3_ep8` (the bi-encoder of the best hybrid) and `outputs/ckpt/rerank_bert/model.pt` (cross-encoder), both made by `run_finetune.sh`; `run_self_train.sh` trains them first if they are missing (same settings, ~4-5 h on one L4). Every round writes `outputs/pseudo/round<r>.json`, its own Kaggle files (`<studentID>_st_r<r>_{bi,hyb,ce}.csv`) and a summary in `outputs/logs/self_train_summary.json`.

### On SageMaker

Packages and `~/.cache` are wiped when the notebook stops, so keep the model cache inside the persistent folder:

```bash
export HF_HOME=/home/ec2-user/SageMaker/hf
pip install -r requirements.txt
```

## Files

| path | what |
|---|---|
| `src/utils.py` | data loading, seeds, val split, Recall@k, submission writer |
| `src/eda.py` | dataset statistics and plots |
| `src/bm25.py` | sparse BM25 over title + store + features + description |
| `src/dense.py` | zero-shot bi-encoder retrieval (default `bert-base-uncased`) |
| `src/finetune.py` | fine-tuning BERT with pointwise / pairwise / listwise ranking losses |
| `src/hybrid.py` | BM25 + fine-tuned BERT fusion, candidate export |
| `src/rerank.py` | cross-encoder reranking of the hybrid candidates |
| `src/pseudo_label_analysis.py` | precision / coverage of pseudo labels, calibrated on val |
| `src/self_train.py` | self-training loop with pseudo labels on val/test reviews |
| `run_self_train.sh` | self-training with the exact settings of the submitted run (`aws_one_cell.py` calls it) |
| `aws_one_cell.py` | optional: runs the same scripts in one SageMaker notebook cell |
| `docs/eda.md` | EDA findings |
| `experiments.md` | all runs with validation / Kaggle scores |

Seeds are fixed to 42 for Python, NumPy and PyTorch.

## Pretrained models

Only checkpoints whose training data is documented and contains no Amazon data used for retrieval / QA training are allowed (course rule + TA answers). The pipeline starts from `bert-base-uncased` (BookCorpus + English Wikipedia, MLM + NSP; see its model card). `intfloat/e5-base-v2` was used in early experiments but is not allowed (training data undocumented), so none of those runs is part of the final solution.
