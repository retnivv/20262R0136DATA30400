# 20262R0136DATA30400

DATA304 (2026 Fall) final project: match a group of 5 reviews to the product they describe, out of a 50,000-item catalog. Metric is Recall@10.

Final submission: `2021190616_final.csv`, Kaggle public Recall@10 **0.88588**. It is written by `run_final.sh` (section "Reproducing the final submission").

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

Seeds are fixed to 42 for Python, NumPy and PyTorch (`src/utils.py`, `set_seed`). The submitted run used one NVIDIA L4 (24 GB), torch 2.10.0+cu128, transformers 5.20.2.

## Reproducing the final submission

Two ways. Both end with the same command and write `./2021190616_final.csv`.

### A. Quick reproduction from the saved files (CPU, about 8 minutes)

1. Download `state_e5_dapt_full.zip` (1.66 GB): **Google Drive link: (added before the deadline)**
2. Unpack it into the repository and run the pipeline:

```bash
python src/pack_state.py unpack /path/to/state_e5_dapt_full.zip   # restores the files under outputs/ with their times
bash run_final.sh data 2021190616                                # PYTHON=/path/to/python if "python" is not the venv's
```

`run_final.sh` skips every step whose output is already there, so only the last step (the score fusion, `src/final_fuse.py`) runs. Checked on 2026-12-17 in a fresh clone on a laptop (7 min 33 s): rank 1 is the same as in the submitted file for all 19,858 queries and 99.7% of the rows are identical; the laptop-made file scored the same 0.88588 on Kaggle. The small difference comes from floating-point sums on another machine. The archive also holds the submitted file itself (`outputs/submissions/2021190616_best_e5_dapt.csv` before the run overwrites it).

What the archive holds:

| file | made by step |
|---|---|
| `outputs/ckpt/dapt_bert/` | `dapt`: start model of the cross-encoders |
| `outputs/cands/hybrid_e5_{train,val,test}.npz` | `bi` + `hyb`: top-100 candidates with BM25 and bi-encoder scores |
| `outputs/cands/final_teacher_e5_dapt_{val,test}_scores.npz`, `outputs/pseudo/final_teacher_e5_dapt.json` | `teacher`, `pseudo`: teacher scores and the pseudo labels picked from them |
| `outputs/ckpt/final_ce_e5_dapt/`, `outputs/cands/final_ce_e5_dapt_{val,test}_scores.npz` | `final`: final cross-encoder and its scores |
| `outputs/ckpt/rm_e5/`, `outputs/cands/rm_e5_emb.npz` | `rm`: review-to-review encoder and its vectors |
| `outputs/logs/`, `outputs/submissions/`, `outputs/*_top10.json` | logs and files of the submitted run |

To compute the scores again from the model weights instead of reading the saved score files (GPU; about 4 h 45 min on an L4 for the cross-encoder at depth 100, plus a few minutes for the review vectors):

```bash
RESCORE=1 bash run_final.sh data 2021190616
```

Two checkpoints are **not** in the archive: the bi-encoder `ft_e5_c510` and the teacher cross-encoder `final_teacher_e5_dapt`. They were trained on a SageMaker account that could not be opened any more after 2026-12-15, before they were downloaded. Their outputs are in the archive (the candidate files and the teacher scores / pseudo labels), and nothing after them needs the weights. Both are trained again by the full run below.

### B. Full run from scratch (GPU, about 16.5 h on one L4)

```bash
bash run_final.sh data 2021190616            # in a clone without the archive
DRY_RUN=1 bash run_final.sh data 2021190616  # print the commands only
```

| step | what | time on an L4 |
|---|---|---|
| `dapt` | `bert-base-uncased` trained one more epoch on the provided text only (catalog + train / test reviews; masked language modelling + a same-source pair task; no label) -> `outputs/ckpt/dapt_bert` | 41 min (measured on an 8 GB laptop GPU) |
| `bi` | bi-encoder `ft_e5_c510` from `intfloat/e5-base`: the 5 reviews packed into chunks of <= 510 tokens (no review is cut), chunk scores pooled by logsumexp; listwise (InfoNCE) loss with in-batch + 3 BM25 hard negatives; best of up to 8 epochs on val | 1 h 41 min |
| `hyb` | hybrid `0.3 z(BM25) + 0.7 z(bi-encoder)` (weight picked on val), top-100 candidates per query | 7 min |
| `teacher` | cross-encoder from `dapt_bert`, trained on train only: [review chunk <= 320 tokens, item text], listwise loss over 1 gold + 7 hybrid negatives (3 from ranks 1-10, near-duplicate titles skipped), reviews shuffled every time, 3 epochs; scores the top-30 | 4 h 39 min |
| `pseudo` | pseudo labels for val + test queries: rank 1 of the teacher, kept when the cross-encoder alone and the hybrid alone agree, the margin over rank 2 reaches the smallest value with >= 90% precision on val, one query per item (`src/pick_pseudo.py`; 4,118 labels) | < 1 min |
| `final` | the same cross-encoder recipe on train + pseudo labels; val picks the rerank depth (30 / 50 / 100; picked 100) and the hybrid weight | 8 h 43 min |
| `rm` | review-to-review bi-encoder `rm_e5` from `intfloat/e5-base`: the 5 reviews of a train item split 2 + 3 are a positive pair; then vectors of all review sets (`src/review_match.py`) | 32 min |
| `fuse` | score fusion on CPU (below) -> four files, the last one copied to `2021190616_final.csv` | 8 min (laptop CPU) |

A step is skipped when its output is there, and a stopped step continues from its last saved state when the same command is run again (details and options at the top of `run_final.sh`). `aws_final_cell.py` runs the same script step by step in one SageMaker notebook cell and prints the package versions.

Training again does not give bit-identical weights (bfloat16 autocast, GPU kernels are not bit-exact across machines even with seed 42), so a full run ends close to the submitted file but not on it. Measured for the first trained stage (2026-12-17): the bi-encoder trained again on another GPU with the same command, everything after it recomputed, gave Kaggle 0.88478 instead of 0.88588 (val Recall@10 0.8200 instead of 0.8215; 9.2 of the 10 items per query shared). The exact submitted file comes from way A.

### What the fusion does (`src/final_fuse.py`, `src/two_case.py`)

`meta = z(cross-encoder) + w z(hybrid)` (`w` picked on val) is the review -> catalog score of a candidate. A test answer can be a train item, and for a train item its 5 train reviews with their fields are known, so the candidates are split in two:

- train candidates: `meta + 0.5 z(review-to-review BM25) + 1.0 z(review-to-review encoder)` plus `0.5 x` the log-likelihood ratios of the query's review timestamps, helpful votes, review lengths and verified flags under the item's own 5 train reviews (a product is reviewed within a narrow period, so the timestamps tell which train item a review set belongs to);
- the other candidates: `meta` plus `1.0 x` the likelihood ratio of the timestamps under a review time predicted from the item's catalog text (ridge regression on TF-IDF).

Each side is turned into probabilities (softmax, temperature fitted on val) and the two lists are merged with a per-query probability that the answer is a train item (`--gate mass`: estimated from how the evidence of the test queries is distributed compared with the val queries, whose answers are never train items; no label is used). Train items that the first stage left outside the top-100 can still enter through their review-memory scores (`--outside 5`). Then hubness reduction (inverted softmax over the test pool, `tau 2`, `lam 0.5`). The four files of one run:

| file `outputs/submissions/2021190616_<tag>.csv` | what | Kaggle public |
|---|---|---|
| `clean_e5_dapt` | teacher scores, review BM25 + timestamps on the train side, no pseudo labels, no hubness reduction | 0.81820 |
| `teacher_e5_dapt` | + hubness reduction | 0.82405 |
| `final_e5_dapt` | final cross-encoder (pseudo labels, depth 100), same rule | 0.85597 |
| `best_e5_dapt` = `2021190616_final.csv` | + review encoder, other review fields, catalog time, per-query gate | **0.88588** |

Val gold items are never train-split items, so val cannot measure the train-item side: the weights of that side were picked on the Kaggle public board (`docs/decision_log.md`).

## Baselines and earlier stages

Each script prints Recall@1/@10 on a fixed 2,000-query validation split taken from `train_gold.json` (seed 42), then writes `outputs/submissions/<studentID>_<name>.csv` (Kaggle file) and `outputs/<name>_{val,test}_top10.json` (top-10 lists for error analysis). All runs with their validation and Kaggle scores are in `experiments.md`.

| method | command | Kaggle public |
|---|---|---|
| BM25 | `python src/bm25.py --data_dir data --query_mode log --k1 3.0 --b 1.0` | 0.51586 |
| dense retrieval, zero-shot `bert-base-uncased` | `python src/dense.py --data_dir data --query_mode mean` (`concat`: 0.02336) | 0.01933 |
| dense retrieval, zero-shot `intfloat/e5-base` | `python src/dense.py --data_dir data --model intfloat/e5-base --query_mode concat --max_len 256 --name dense_e5v1_zs` | 0.41172 |
| fine-tuning with learning-to-rank, BERT bi-encoder | `bash run_finetune.sh data` (pointwise / pairwise / listwise with 3 BM25 hard negatives) | 0.36348 / 0.51616 / 0.55071 |
| fine-tuned e5 bi-encoder alone | step `bi` of `run_final.sh` (score of the 2026-12-17 retraining, `src/probes/bi_e5_retrain_local.sh`) | 0.68345 |
| BM25 + fine-tuned e5 bi-encoder (hybrid) | step `hyb` | 0.73743 |
| + cross-encoder reranking | step `final`, no train-review rule | 0.78859 |
| BM25 + review timestamps, no neural model | `python src/probes/bm25_time_baseline.py`, then `python src/final_fuse.py --scores bm25only --tag bm25_time --time_model mix --hub 2:0.5 --primary none --zr_w 0 --time_w 0.5` | 0.63510 |
| final method | `bash run_final.sh data 2021190616` | **0.88588** |

`bash run_baselines.sh data` runs the EDA, BM25 and the zero-shot BERT rows; `python src/dense.py ... --limit 100` runs on a tiny subset to check the code on CPU.

### Fine-tuning with learning-to-rank (`src/finetune.py`)

Batches hold each query's gold item, the other queries' gold items (in-batch negatives) and `--n_neg` hard negatives sampled from the top-30 wrong items of BM25. `--loss` picks the objective:

| loss | objective |
|---|---|
| `pointwise` | BCE on every (query, item) score, gold = 1, negatives = 0 |
| `pairwise` | hinge: gold score must exceed each negative by `--margin` |
| `listwise` | InfoNCE: softmax over gold + negatives with temperature `--tau` |

`--patience N` turns on early stopping: val Recall@10 is checked after every epoch, training stops after N epochs without improvement, and the best epoch is saved to `outputs/ckpt/<name>/` and used for the test predictions.

### Earlier pipelines (kept for the ablations in the report)

- `python src/hybrid.py --ckpt outputs/ckpt/ft_bert_listwise_neg3_ep8` and `python src/rerank.py --epochs 2 --eval_every_epoch`: BM25 + fine-tuned BERT hybrid (0.67982) and a BERT cross-encoder on its top-30 (0.71376).
- `bash run_self_train.sh data`: self-training loop with pseudo labels on the unlabelled val / test reviews (`src/self_train.py`; 0.72575).
- `RETRIEVER=bert CE_INIT=bert TEACHER_DEPTHS="30 50 100" bash run_final.sh data 2021190616`: the final pipeline from `bert-base-uncased` only (best file 0.86927 on 2026-12-13). `bash run_tta.sh data 2021190616` averages a second review order on top of it.
- `src/probes/`: one-off checks and pilots behind the choices (each is referenced from `experiments.md` or `docs/failure_analysis.md`); `src/probes/fuse_grid.py` makes the ablation files of the fusion.

## Files

| path | what |
|---|---|
| `run_final.sh` | final pipeline, all steps (`aws_final_cell.py` calls it) |
| `src/utils.py` | data loading, seeds, val split, Recall@k, submission writer |
| `src/bm25.py` | sparse BM25 over title + store + features + description |
| `src/dense.py` | zero-shot bi-encoder retrieval |
| `src/finetune.py` | bi-encoder fine-tuning with pointwise / pairwise / listwise ranking losses |
| `src/hybrid.py` | BM25 + bi-encoder fusion, candidate export |
| `src/dapt_pretrain.py` | one more pretraining epoch of `bert-base-uncased` on the provided text |
| `src/rerank.py` | cross-encoder training and reranking of the hybrid candidates |
| `src/pick_pseudo.py` | pseudo labels from one cross-encoder run |
| `src/review_match.py` | review-to-review bi-encoder for the two-case rule |
| `src/final_fuse.py`, `src/two_case.py` | score fusion: two-case rule with the train reviews as a memory, per-query gate, hubness reduction, Kaggle files |
| `src/pack_state.py` | pack / unpack the files of a run (the Google Drive archive) |
| `src/self_train.py`, `src/pseudo_label_analysis.py`, `run_self_train.sh`, `run_tta.sh`, `run_finetune.sh`, `run_baselines.sh` | earlier pipelines and baselines |
| `src/eda.py`, `docs/eda.md` | dataset statistics, plots and findings |
| `experiments.md` | all runs with validation / Kaggle scores |
| `docs/decision_log.md`, `docs/failure_analysis.md` | why each choice was made; what did not work |
| `llm_logs/` | every GPT-4o mini prompt and output, with the call count |

On SageMaker, packages and `~/.cache` are wiped when the notebook stops, so keep the model cache inside the persistent folder (`export HF_HOME=/home/ec2-user/SageMaker/hf`).

## Pretrained models

Only checkpoints whose training data is documented and that were not trained on Amazon data for retrieval / QA are used (course rule + TA answers).

| checkpoint | used for | training data (source) |
|---|---|---|
| `bert-base-uncased` | start of the cross-encoders (through the `dapt` step) | BookCorpus + English Wikipedia, masked language modelling + next sentence prediction (model card) |
| `intfloat/e5-base` (v1) | start of the bi-encoder and of the review-to-review encoder | initialised from `bert-base-uncased`; contrastive pretraining on CCPairs (Wikipedia, Reddit, Common Crawl web pages, StackExchange, S2ORC, news, and smaller QA collections), then supervised training on NLI, MS MARCO passage ranking and NQ. The model card refers to the paper for the training details: Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training", arXiv:2212.03533 (Sections 3, 4.2, 5.1 and Appendix A). No Amazon dataset is among the training data. |

`intfloat/e5-base-v2` is not used: its training data is not documented (TA answer, 2026-11-13). Early experiments with it were discarded and are not part of any reported result.

## LLM usage

GPT-4o mini was called 102 times (limit 1,000) for one pilot: synthetic reviews written from catalog metadata only (`src/gpt_synth_reviews.py`). No review text was sent. The pilot showed no gain, so no LLM output is used in the final pipeline. All prompts and outputs are in `llm_logs/` (`call_count.json` holds the total).
