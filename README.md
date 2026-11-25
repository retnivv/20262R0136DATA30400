# 20262R0136DATA30400

DATA304 (2026 Fall) final project: match a group of 5 reviews to the product they describe, out of a 50,000-item catalog. Metric is Recall@10.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the provided files in `data/` (or pass another folder with `--data_dir`):

```
data/
  catalog.json
  train_gold.json
  test_queries.json
  category_taxonomy.txt
```

## Run

Everything at once:

```bash
bash run_baselines.sh data <studentID>
```

Or step by step:

```bash
python src/eda.py --data_dir data                       # stats -> outputs/eda_stats.json, plots -> figures/
python src/bm25.py --data_dir data --query_mode log --k1 3.0 --b 1.0
python src/dense.py --data_dir data --query_mode mean   # GPU recommended
```

Each retrieval script prints Recall@1/@10 on a fixed 2,000-query validation split taken from `train_gold.json` (seed 42), then writes
- `outputs/submissions/<studentID>_<name>.csv` : Kaggle submission (`query_id,item_id_1,...,item_id_10`)
- `outputs/<name>_{val,test}_top10.json` : top-10 lists kept for error analysis

`python src/dense.py ... --limit 100` runs on a tiny subset to check the code on CPU.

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
| `src/dense.py` | bi-encoder retrieval with `intfloat/e5-base-v2` |
| `docs/eda.md` | EDA findings |
| `experiments.md` | all runs with validation / Kaggle scores |

Seeds are fixed to 42 for Python, NumPy and PyTorch.
