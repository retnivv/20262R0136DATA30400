# 20262R0136DATA30400

DATA304 (2026 Fall) final project: match a group of 5 reviews to the product they describe, out of a 50,000-item catalog. Metric: Recall@10.

**Final submission: `2021190616_final.csv`, Kaggle public Recall@10 0.88588.** It is written by `run_final.sh`.

## Contents

| path | what |
|---|---|
| `run_final.sh` | the final pipeline, all steps, from the raw data to `2021190616_final.csv` |
| `run_baselines.sh`, `run_finetune.sh` | baselines: BM25, zero-shot dense retrieval, fine-tuning with learning-to-rank |
| `src/` | the code the three scripts call (table at the end) |
| `src/analysis/` | ablation files, the baseline without a neural model, the retraining check, the e5 loss comparison and the negative results of the report |
| `aws_final_cell.py` | one SageMaker notebook cell that calls `run_final.sh` step by step (how the submitted run was started) |
| `data/` | the provided dataset, gzip-compressed |
| `llm_logs/` | every GPT-4o mini prompt and output, with the call count |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11-3.13; Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The provided dataset is in the repo (`data/catalog.json.gz`, `train_gold.json.gz`, `test_queries.json.gz`, `category_taxonomy.txt`; 63 MB instead of 191 MB) and is read as is. Nothing has to be downloaded or unpacked. The `.gz` files are byte-for-byte the provided JSON files. Every script takes the data folder as an argument (`--data_dir`, default `data`; first argument of the `.sh` scripts).

Seeds are fixed to 42 for Python, NumPy, PyTorch and CUDA (`src/utils.py`, `set_seed`). The submitted run used one NVIDIA L4 (24 GB), torch 2.10.0+cu128, transformers 5.20.2. The quick reproduction was checked with Python 3.13.5 and exactly the versions of `requirements.txt`. The full run downloads `bert-base-uncased` and `intfloat/e5-base` from the Hugging Face Hub once.

## Reproducing the final submission

Two ways. Both use the same command and write `./2021190616_final.csv`.

### A. Quick reproduction from the saved files (CPU, about 8 minutes)

1. Download `state_e5_dapt_full.zip` (1.66 GB): https://drive.google.com/file/d/1eCjCcCOm0y75pMuvJJQ1BFieUJBlxoxS/view?usp=sharing
2. Unpack it into the repository and run the pipeline:

```bash
python src/pack_state.py unpack /path/to/state_e5_dapt_full.zip   # restores the files under outputs/
bash run_final.sh data 2021190616                                # PYTHON=/path/to/python if "python" is not the venv's
```

`run_final.sh` skips every step whose output is already there, so only the last step (the score fusion) runs. Checked in a fresh clone on a laptop (2026-12-17, 7 min 33 s): the file scored the same 0.88588 on Kaggle. Compared with the file made on the server, rank 1 is the same for all 19,858 queries and 99.7% of the rows are identical; the rest are floating-point sums on another machine.

The archive holds the outputs of every step:

| file | step |
|---|---|
| `outputs/ckpt/dapt_bert/` | `dapt`: start model of the cross-encoders |
| `outputs/cands/hybrid_e5_{train,val,test}.npz` | `bi` + `hyb`: top-100 candidates with BM25 and bi-encoder scores |
| `outputs/cands/final_teacher_e5_dapt_{val,test}_scores.npz`, `outputs/pseudo/final_teacher_e5_dapt.json` | `teacher`, `pseudo`: teacher scores and the pseudo labels picked from them |
| `outputs/ckpt/final_ce_e5_dapt/`, `outputs/cands/final_ce_e5_dapt_{val,test}_scores.npz` | `final`: final cross-encoder and its scores |
| `outputs/ckpt/rm_e5/`, `outputs/cands/rm_e5_emb.npz` | `rm`: review-to-review encoder and its vectors |
| `outputs/logs/`, `outputs/submissions/` | logs and Kaggle files of the submitted run |

To compute the scores again from the model weights instead of reading the saved score files (GPU, about 4 h 45 min on an L4):

```bash
RESCORE=1 bash run_final.sh data 2021190616
```

Two checkpoints are not in the archive: the bi-encoder `ft_e5_c510` and the teacher cross-encoder `final_teacher_e5_dapt`. They stayed on a SageMaker instance that could not be opened any more after 2026-12-15. Their outputs are in the archive (candidate files, teacher scores, pseudo labels) and no later step needs the weights. The full run trains both again.

### B. Full run from scratch (GPU, about 16.5 h on one L4)

```bash
bash run_final.sh data 2021190616            # in a clone without the archive
DRY_RUN=1 bash run_final.sh data 2021190616  # print the commands only
```

A step is skipped when its output is there, and a stopped step continues from its last saved state when the same command is run again (options at the top of `run_final.sh`).

Training again does not give bit-identical weights (bfloat16 autocast; GPU kernels are not bit-exact across machines even with seed 42), so a full run ends close to the submitted file, not on it. Measured for the first trained step (2026-12-17, `src/analysis/bi_e5_retrain_local.sh`): the bi-encoder trained again on another GPU with the same command and everything after it recomputed gave Kaggle 0.88478 instead of 0.88588. The exact submitted file comes from way A.

## Method

| step | what | time on an L4 |
|---|---|---|
| `dapt` | `bert-base-uncased` trained one more epoch on the provided text only (catalog, train and test reviews): masked language modelling + a same-source pair task, no label (`src/dapt_pretrain.py`) | 41 min (8 GB laptop GPU) |
| `bi` | bi-encoder from `intfloat/e5-base`: the 5 reviews packed into chunks of <= 510 tokens (no review is cut), chunk scores pooled by logsumexp; listwise (InfoNCE) loss with in-batch + 3 BM25 hard negatives; best of up to 8 epochs on val (`src/finetune.py`) | 1 h 41 min |
| `hyb` | hybrid `0.3 z(BM25) + 0.7 z(bi-encoder)` (weight picked on val), top-100 candidates per query (`src/hybrid.py`) | 7 min |
| `teacher` | cross-encoder from the `dapt` model, trained on train only: [review chunk <= 320 tokens, item text], listwise loss over 1 gold + 7 hybrid negatives, reviews shuffled every time, 3 epochs (`src/rerank.py`) | 4 h 39 min |
| `pseudo` | pseudo labels for the unlabelled val / test queries: rank 1 of the teacher, kept when cross-encoder and hybrid agree and the margin over rank 2 reaches the value with >= 90% precision on val, one query per item (`src/pick_pseudo.py`; 4,118 labels) | < 1 min |
| `final` | the same cross-encoder recipe on train + pseudo labels; val picks the rerank depth (100) and the hybrid weight | 8 h 43 min |
| `rm` | review-to-review bi-encoder from `intfloat/e5-base`: the 5 reviews of a train item split 2 + 3 are a positive pair (`src/review_match.py`) | 32 min |
| `fuse` | score fusion on CPU (`src/final_fuse.py`, `src/two_case.py`) -> `2021190616_final.csv` | 8 min (laptop CPU) |

**Fusion.** `meta = z(cross-encoder) + w z(hybrid)` is the review -> catalog score of a candidate. A test answer can be a train item, and for a train item its 5 train reviews with their fields are known, so the candidates are split in two:

- train candidates: `meta + 0.5 z(review-to-review BM25) + 1.0 z(review-to-review encoder)` plus `0.5 x` the log-likelihood ratios of the query's review timestamps, helpful votes, review lengths and verified flags under the item's own 5 train reviews;
- the other candidates: `meta` plus the likelihood ratio of the timestamps under a review time predicted from the item's catalog text (ridge regression on TF-IDF).

Each side is turned into probabilities (softmax, temperature fitted on val) and the two lists are merged with a per-query probability that the answer is a train item (estimated from the score distributions of the test and val queries; no label is used). Train items outside the top-100 can still enter through their review scores. The last step is hubness reduction (inverted softmax over the test pool).

Val gold items are never train-split items, so val cannot measure the train-item side: the weights of that side were picked on the Kaggle public leaderboard.

## Results (Kaggle public Recall@10)

Every script prints Recall@10 on a fixed 2,000-query validation split of `train_gold.json` (seed 42) and writes `outputs/submissions/2021190616_<name>.csv`.

### Baselines and stages

| method | command | Kaggle |
|---|---|---|
| BM25 | `bash run_baselines.sh data` | 0.51586 |
| dense retrieval, zero-shot `bert-base-uncased` (mean of 5 review vectors / reviews joined) | `bash run_baselines.sh data` | 0.01933 / 0.02336 |
| dense retrieval, zero-shot `intfloat/e5-base` | `python src/dense.py --model intfloat/e5-base --query_mode concat --max_len 256 --name dense_e5v1_zs` | 0.41172 |
| fine-tuning with learning-to-rank, BERT bi-encoder: pointwise / pairwise / listwise | `bash run_finetune.sh data` | 0.36348 / 0.51616 / 0.55071 |
| fine-tuned e5 bi-encoder alone | step `bi` (`src/analysis/bi_e5_retrain_local.sh` also writes its test top-10) | 0.68345 |
| BM25 + fine-tuned e5 bi-encoder (hybrid) | step `hyb` | 0.73743 |
| + cross-encoder reranking | step `final`, before the fusion with the train reviews | 0.78859 |
| BM25 + review timestamps, no neural model | `python src/analysis/bm25_time_baseline.py`, then `python src/final_fuse.py --scores bm25only --tag bm25_time --time_model mix --hub 2:0.5 --primary none --zr_w 0 --time_w 0.5` | 0.63510 |
| **final method** | `bash run_final.sh data 2021190616` | **0.88588** |

`run_finetune.sh` trains the three ranking losses on the same batches (`src/finetune.py --loss`): `pointwise` is BCE on every (query, item) score, `pairwise` a hinge loss between the gold item and each negative, `listwise` InfoNCE over the gold item and all negatives. Negatives are the other queries' gold items in the batch plus 3 hard negatives from the BM25 top-30.

The same pipeline from `bert-base-uncased` only: `RETRIEVER=bert CE_INIT=bert TEACHER_DEPTHS="30 50 100" bash run_final.sh data 2021190616` (its hybrid stage: 0.67187).

### Files written by one run of `run_final.sh`

| file `outputs/submissions/2021190616_<tag>.csv` | what | Kaggle |
|---|---|---|
| `clean_e5_dapt` | teacher cross-encoder, review BM25 + timestamps on the train side, no pseudo labels, no hubness reduction | 0.81820 |
| `teacher_e5_dapt` | + hubness reduction | 0.82405 |
| `final_e5_dapt` | final cross-encoder (pseudo labels, depth 100), same rule | 0.85597 |
| `best_e5_dapt` = `2021190616_final.csv` | + review encoder, other review fields, catalog time, per-query probability | **0.88588** |

### Ablation: one part left out of the final method

After way A or B, `src/analysis/fuse_grid.py` writes one file per setting (CPU, about 10 min):

```bash
BEST=zd=1,help=0.5,len=0.5,ver=0.5,cat=1,gate=mass,out=5
python src/analysis/fuse_grid.py final_ce_e5_dapt outputs --dense outputs/cands/rm_e5_emb.npz \
  --set ab_full:$BEST ab_notime:$BEST,time=0 ab_nofields:$BEST,help=0,len=0,ver=0
```

| removed part | keys changed | Kaggle | vs full |
|---|---|---|---|
| nothing | | 0.88588 | |
| review timestamps | `time=0` | 0.85718 | -2.87 |
| helpful votes, review length, verified purchase | `help=0,len=0,ver=0` | 0.87370 | -1.22 |
| time predicted from the catalog text | `cat=0` | 0.88246 | -0.34 |
| all review fields other than the text | the three above | 0.82395 | -6.19 |
| review-to-review bi-encoder | `zd=0` | 0.88165 | -0.42 |
| review-to-review BM25 | `zr=0` | 0.88357 | -0.23 |
| per-query probability (constant 0.5 instead) | `gate=none` | 0.87793 | -0.80 |
| train items from outside the top-100 | `out=0` | 0.88357 | -0.23 |
| hubness reduction | file `2021190616_best_e5_dapt_nohub.csv` of `run_final.sh` | 0.87259 | -1.33 |

## Numbers of the report and the commands behind them

All commands run from the repository root after way A or B above (they read `outputs/`). GPU rows took the times shown on a laptop RTX 4060 (8 GB); every script prints validation Recall@10 and writes a Kaggle file under its output folder.

**Table 1, e5 bi-encoder rows** (all `intfloat/e5-base`, review chunks of <= 510 tokens unless noted)

| report row | command | val / Kaggle |
|---|---|---|
| listwise loss (the `bi` step trained again) | `bash src/analysis/bi_e5_retrain_local.sh` | 0.6465 / 0.6835 |
| pointwise, pairwise loss | `bash src/analysis/bi_e5_losses_local.sh` (about 3 h each) | 0.4815 / 0.5278, 0.6175 / 0.6582 |
| reviews concatenated and cut at 384 tokens; hybrid without hard negatives | `bash src/analysis/bi_e5_ablations_local.sh` (after the loss runs; also fuses every model with BM25) | 0.6085 / 0.6458; 0.6900 / 0.6965 |
| BM25 + BERT bi-encoder | `RETRIEVER=bert CE_INIT=bert TEACHER_DEPTHS="30 50 100" bash run_final.sh data 2021190616`, hybrid stage | 0.6640 / 0.6719 |

The other rows of Table 1 are in "Baselines and stages" above.

**Table 3, rows not in the ablation table above** (same `fuse_grid.py` command and `BEST` settings)

| report row | how | Kaggle |
|---|---|---|
| neither of the two review-to-review text scores | `--set ab_notext:$BEST,zr=0,zd=0` | 0.87813 |
| re-ranking depth 30 instead of 100 | final cross-encoder scores cut to the hybrid top-30 (`final_ce_e5_dapt_d30`), then the `BEST` settings | 0.85436 |
| no cross-encoder | the hybrid score in place of the cross-encoder score (`ce = hyb`, `w = 0`), then the `BEST` settings | 0.85980 |

**Negative results (i)-(iii) of the report** (CPU)

| idea | command | result |
|---|---|---|
| (i) learned combiner (gradient-boosted trees) | `bash src/analysis/ltr_e5_rerun.sh` (runs `src/ltr_fuse.py`) | CV 0.868, Kaggle 0.57961 |
| (ii) category of the query | `python src/category_signal.py --hybrid hybrid_e5 --rerank final_ce_e5_dapt --w_hyb 1.0 --cat_norm raw` | val +0.3 with the true leaf category |
| (iii) score propagation over an item graph | `python src/analysis/graph_e5_probe.py` (23 min) | val and Kaggle within noise |

## Source files

| file | what |
|---|---|
| `src/utils.py` | data loading, seeds, val split, Recall@k, submission writer |
| `src/bm25.py` | BM25 over title + store + features + description |
| `src/dense.py` | zero-shot bi-encoder retrieval |
| `src/finetune.py` | bi-encoder fine-tuning with pointwise / pairwise / listwise ranking losses |
| `src/hybrid.py` | BM25 + bi-encoder fusion, candidate export |
| `src/dapt_pretrain.py` | one more pretraining epoch of `bert-base-uncased` on the provided text |
| `src/rerank.py` | cross-encoder training and reranking of the hybrid candidates |
| `src/pick_pseudo.py`, `src/self_train.py`, `src/pseudo_label_analysis.py` | pseudo-label selection |
| `src/review_match.py` | review-to-review bi-encoder |
| `src/final_fuse.py`, `src/two_case.py` | score fusion and Kaggle files |
| `src/pack_state.py` | pack / unpack the files of a run (the Google Drive archive) |
| `src/ltr_fuse.py`, `src/category_signal.py` | negative results (i) and (ii) of the report |
| `src/eda.py` | dataset statistics and plots |
| `src/gpt_synth_reviews.py` | the GPT-4o mini pilot (see "LLM usage") |

## Pretrained models

Only checkpoints whose training data is documented and that were not trained on Amazon data for retrieval / QA are used.

| checkpoint | used for | training data (source) |
|---|---|---|
| `bert-base-uncased` | start of the cross-encoders (through the `dapt` step) | BookCorpus + English Wikipedia, masked language modelling + next sentence prediction (model card) |
| `intfloat/e5-base` (v1) | start of the bi-encoder and of the review-to-review encoder | initialised from `bert-base-uncased`; contrastive pretraining on CCPairs (Wikipedia, Reddit, Common Crawl web pages, StackExchange, S2ORC, news, and smaller QA collections), then supervised training on NLI, MS MARCO passage ranking and NQ. The model card refers to the paper for the training details: Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training", arXiv:2212.03533 (Sections 3, 4.2, 5.1 and Appendix A). No Amazon dataset is among the training data. |

## LLM usage

GPT-4o mini was called 102 times (limit 1,000) for one pilot: synthetic reviews written from catalog metadata only (`src/gpt_synth_reviews.py`). No review text was sent. The pilot showed no gain, so no LLM output is used in the final pipeline. All prompts and outputs are in `llm_logs/` (`call_count.json` holds the total).
