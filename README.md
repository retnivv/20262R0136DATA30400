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

### Final pipeline (`run_final.sh`)

```bash
bash run_final.sh data 2021190616            # GPU, ~9.5 h on one L4 when the hybrid candidates already exist
DRY_RUN=1 bash run_final.sh data 2021190616  # print the commands only
```

Steps (each skipped when its output already exists; details at the top of the script):

1. `bi`: bi-encoder `ft_bert_c510` (bert-base-uncased, the 5 reviews packed into chunks of <= 510 tokens, so no review is cut; listwise loss with in-batch + 3 BM25 hard negatives; best of up to 8 epochs on val).
2. `hyb`: hybrid `0.3 z(BM25) + 0.7 z(bi-encoder)`, top-100 candidates per query (`outputs/cands/hybrid_c510_*.npz`).
3. `teacher`: cross-encoder trained on train only (review chunks <= 320 tokens + item text, listwise loss over 1 gold + 7 hybrid negatives with 3 from ranks 1-10 and near-duplicate titles skipped, reviews shuffled every time, 3 epochs), reranks the top-30, 50 or 100 (depth picked on val; the run picked 100). Fused with `final_fuse.py` -> **`<studentID>_clean.csv`** (uses only the provided training data) and, with hubness reduction over the test pool, **`<studentID>_teacher.csv`** (Kaggle public 0.82888, the best submission as of 2026-12-12; also `_teacher_nohub.csv`, `_teacher_t4_l0.5.csv`).
4. `pseudo`: pseudo labels from the teacher on val + test (`src/pick_pseudo.py`, same rule as `self_train.py`).
5. `final`: the same cross-encoder recipe on train + pseudo labels, then the same fusion with hubness reduction -> **`<studentID>_final.csv`** (also `_final_nohub.csv` and `_final_t4_l0.5.csv`).

Fusion (`src/final_fuse.py`, `src/two_case.py`; CPU, about 3 minutes per version). `meta = z(ce) + w z(hybrid)` (`w` picked on val) is the review -> catalog score. A test answer can be a train item (TA answer), and for a train item its 5 train reviews are known, so the candidates are split in two:

- train candidates: `meta + 0.5 z(review-to-review BM25)` plus `0.5 x` the likelihood ratio of the query's review timestamps under the item's own review times (a product is reviewed within a narrow period, so the timestamps tell which train item the reviews belong to);
- the other candidates: `meta` only.

Each side is turned into probabilities (softmax, temperature fitted on val) and the two lists are merged with `p = 0.5`, the share of queries whose answer is a train item. Then hubness reduction (inverted softmax over the test pool, `tau 2`, `lam 0.5`) for the `teacher` / `final` files. Val gold items are never train-split items, so val cannot measure the train-item side: `p` and the two weights were picked on the Kaggle public board (`docs/decision_log.md` D19, D22). `--rule aug` gives the rule used before 2026-12-12 (one list, `meta + 1.0 z(BM25 over the item text with the train reviews appended)`). `clean` is kept apart from the other two because they read the unlabelled test reviews (never a test label).

The fusion alone can be rerun on CPU from the saved score files (`outputs/cands/final_teacher_{val,test}_scores.npz`, in the checkpoint archive):

```bash
python src/final_fuse.py --scores final_teacher --tag teacher --hub 2:0.5 4:0.5 --primary 2:0.5   # -> outputs/submissions/2021190616_teacher.csv
```

Test-time augmentation (after `run_final.sh`):

```bash
bash run_tta.sh data 2021190616                                 # teacher CE, 2 review orders, ~4.5 h on one L4
CES="final_teacher final_ce" bash run_tta.sh data 2021190616    # both cross-encoders (~9 h)
```

The cross-encoder scores val + test once more with the 5 reviews in a second fixed order (seeded per query) and the CE scores of the two orders are averaged (`rerank.py --tta 2`; the first order's scores are reused from `run_final.sh`). Then the same fusion -> `<studentID>_teacher_tta*.csv` / `<studentID>_final_tta*.csv` (`_nohub`, `_t2_l0.5`, `_t4_l0.5`; the file without a suffix = tau 2, lam 0.5).

Quick reproduction (inference only): unzip the checkpoint archive (Google Drive link: added after the final run) into the repository root so that `outputs/ckpt/final_teacher/`, `outputs/ckpt/final_ce/`, `outputs/cands/hybrid_c510_*.npz` and `outputs/pseudo/final_teacher.json` exist, then run the same command. A cross-encoder whose `train_done.json` records the hashes of the current candidates / pseudo labels is not retrained, only re-scored (~1.5 h per model on an L4). Training from scratch on another GPU gives slightly different weights (GPU kernels are not bit-exact even with seed 42), so expect differences around 1 point of Recall@10; the exact submitted files come from the checkpoints. `aws_one_cell.py` prints the package versions of the run.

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
| `run_self_train.sh` | self-training with the exact settings of the 12-09 run (`aws_one_cell.py` calls it) |
| `run_final.sh` | final pipeline: clean and final versions (`aws_one_cell.py` calls it) |
| `src/pick_pseudo.py` | pseudo labels from one cross-encoder run (used by `run_final.sh`) |
| `src/final_fuse.py` | final score fusion, hubness reduction, Kaggle files |
| `src/two_case.py` | two-case rule of the fusion: review memory features (review-to-review BM25, timestamp likelihood ratio, ...) and the merge |
| `src/review_match.py` | review-to-review bi-encoder for the two-case rule (step `rm` of `run_final.sh`; used by the `best` version) |
| `run_tta.sh` | test-time augmentation (2 review orders averaged) on a cross-encoder of `run_final.sh` |
| `aws_one_cell.py` | optional: runs the same scripts in one SageMaker notebook cell |
| `docs/eda.md` | EDA findings |
| `experiments.md` | all runs with validation / Kaggle scores |

Seeds are fixed to 42 for Python, NumPy and PyTorch.

## Pretrained models

Only checkpoints whose training data is documented and contains no Amazon data used for retrieval / QA training are allowed (course rule + TA answers). The pipeline starts from `bert-base-uncased` (BookCorpus + English Wikipedia, MLM + NSP; see its model card). `intfloat/e5-base-v2` was used in early experiments but is not allowed (training data undocumented), so none of those runs is part of the final solution.
