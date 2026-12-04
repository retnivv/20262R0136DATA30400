# Experiment log

Validation = 2,000 train queries held out with seed 42 (`utils.train_val_split`), searched against the full 50k catalog.
Kaggle column = public leaderboard Recall@10 (file `2021190616_<name>.csv`). Private scores come out after the deadline.

Only allowed models are listed: BM25 (no pretrained model) and `bert-base-uncased`. Earlier runs with `intfloat/e5-base-v2` were dropped (TA ruling 2026-11-13, see "Model choice"); they are not part of any result or submission and remain only in the git history (up to commit 228b122).

## Results

| date | method | setting | val R@1 | val R@10 | Kaggle R@10 |
|---|---|---|---|---|---|
| 2026-11-25 | BM25 | k1=1.2 b=0.75, binary query terms (default) | 0.1300 | 0.3735 | |
| 2026-11-25 | BM25 | + log(1+tf) query weights | 0.1560 | 0.4120 | |
| 2026-11-25 | BM25 | log, k1=2.0 b=0.9 | 0.1880 | 0.4645 | |
| 2026-11-25 | BM25 | log, k1=3.0 b=1.0 (**chosen**) | 0.1995 | 0.4845 | 0.51586 |
| 2026-11-25 | BM25 | log, k1=5.0 b=1.0 | 0.1975 | 0.4865 | |
| 2026-11-29 | dense (bert-base-uncased) | mean of 5 review embeddings, zero-shot | 0.0040 | 0.0225 | 0.01933 |
| 2026-11-29 | dense (bert-base-uncased) | 5 reviews concatenated, zero-shot | 0.0040 | 0.0200 | 0.02336 |
| 2026-11-29 | FT BERT + LTR | listwise, 3 BM25 hard negs, best ep 3 (stopped ep 5) | 0.2115 | 0.5190 | 0.55071 |
| 2026-11-29 | FT BERT + LTR | pairwise, 3 BM25 hard negs, best ep 7 (of 8) | 0.1820 | 0.4895 | 0.51616 |
| 2026-11-29 | FT BERT + LTR | pointwise, 3 BM25 hard negs, best ep 3 (stopped ep 5) | 0.0975 | 0.3455 | 0.36348 |
| 2026-11-29 | FT BERT + LTR | listwise, in-batch negatives only, best ep 8 (of 8) | 0.2240 | 0.5555 | 0.55403 |
| 2026-11-29 | hybrid | 0.3 z(BM25) + 0.7 z(FT BERT listwise neg3) | 0.3090 | 0.6625 | 0.67982 |
| 2026-11-29 | hybrid + cross-encoder | BERT CE, pooled [CLS] head, 2 epochs, top-30, z(ce) + 2.0 z(hybrid) | 0.3400 | **0.6920** | **0.71376** |
| 2026-11-29 | cross-encoder only | same, w=0 | 0.3230 | 0.6475 | 0.67781 |

Settings shared by the BERT runs (AWS run 2026-11-29, `results_1129_2003.zip`; Kaggle submitted 2026-12-04):
- Fine-tuning: bs 32, lr 2e-5, warmup 10%, concat query (max 384 tokens), item text max 256 tokens, mean pooling, tau 0.05 (listwise), margin 0.1 (pairwise).
- Up to 8 epochs, early stopping on val R@10 with patience 2, best epoch kept (checkpoint and test predictions).
- Hard negatives: 3 per query, sampled from the top-30 wrong items of BM25 (k1=3, b=1).
- Seed 42 everywhere.

## Fine-tuning notes

Val R@10 per epoch (LR schedule over 8 epochs):

| run | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|---|---|---|---|---|---|---|---|---|
| listwise, 3 hard negs | 0.4640 | 0.4985 | **0.5190** | 0.4905 | 0.5005 | - | - | - |
| pairwise, 3 hard negs | 0.3850 | 0.4170 | 0.4650 | 0.4595 | 0.4660 | 0.4775 | **0.4895** | 0.4850 |
| pointwise, 3 hard negs | 0.3040 | 0.3300 | **0.3455** | 0.3415 | 0.3425 | - | - | - |
| listwise, in-batch only | 0.4465 | 0.5035 | 0.5220 | 0.5365 | 0.5420 | 0.5490 | 0.5465 | **0.5555** |

- Zero-shot BERT is almost useless (R@10 0.02; random would be 0.0002). Plain BERT never learned that a query and a matching text should be close. One epoch of fine-tuning already gives 0.46.
- Concatenating the 5 reviews vs averaging 5 embeddings makes no real difference for zero-shot BERT (both ~0.02).
- Loss order: listwise > pairwise >> pointwise on both val and Kaggle. Pointwise BCE pushes each score to an absolute 0/1 target instead of ranking the gold item above the others for the same query.
- Hard negatives vs in-batch only: val favours in-batch (0.5555 vs 0.5190) but Kaggle is a tie (0.55403 vs 0.55071), so the effect is unclear. With hard negs, train loss kept falling (1.13 -> 0.32 by ep 5) while val peaked at ep 3. BM25 put the gold item in its top-31 for only 67% of train queries, and near-duplicate items (variants of the same product) may act as false negatives. Not yet tested.
- In-batch only was still improving at ep 8 (capped by the 8-epoch limit); the hard-negative runs stopped on their own.
- Pairwise train loss is ~0.001 from epoch 1: margin 0.1 on cosine scores is too easy, so most pairs give no gradient.
- Timing on L4: ~10.5 min/epoch with 3 hard negs, ~5 min/epoch in-batch only; per-epoch eval ~2-3 min.

## BM25 notes

- Doc = title + store + features + description. Dropping description hurt (0.3540 vs 0.3735 at default params).
- Repeating the title 2-3x did not help (0.3745 / 0.3680).
- Small b (0.5) was clearly worse; long docs need full length normalization.
- Higher k1 helped up to ~3, then flat. Picked k1=3.0 b=1.0 rather than 5.0 since the gap is within noise (4 queries out of 2,000).

## Hybrid / cross-encoder notes

Hybrid alpha sweep on val (alpha = weight of BM25, dense = FT BERT listwise neg3):

| alpha | 0 (dense) | 0.1 | 0.2 | **0.3** | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 (BM25) |
|---|---|---|---|---|---|---|---|---|---|
| R@10 | 0.5190 | 0.6025 | 0.6500 | **0.6625** | 0.6460 | 0.6180 | 0.5920 | 0.5395 | 0.4845 |
| R@100 | 0.8555 | 0.9145 | 0.9330 | 0.9380 | 0.9380 | 0.9235 | 0.9115 | 0.8780 | 0.8415 |

- BM25 and the fine-tuned BERT make different mistakes: mixing them adds +0.14 val / +0.13 Kaggle over the fine-tuned model alone (0.5190 -> 0.6625, 0.55071 -> 0.67982).
- Candidate recall of the hybrid: R@30 = 0.8115, R@50 = 0.8725, R@100 = 0.9380. R@30 is the ceiling for the top-30 reranker.
- The hybrid and CE were built on the listwise-neg3 model; the in-batch model would be the other choice. Not tested.

Cross-encoder (bert-base-uncased, linear head on the pooled [CLS] output, listwise over 1 gold + 7 hybrid negatives, 2 epochs):
- Train loss 1.49 (end of ep 1) -> 1.30 (end of ep 2), well below ln 8 = 2.08 (uniform guess over a group of 8), so it learns.
- w sweep, z(ce) + w z(hybrid), val R@10: w=0 0.6475, 0.1 0.6565, 0.25 0.6645, 0.5 0.6810, 1.0 0.6905, **2.0 0.6920**, 4.0 0.6820. R@1 is best at w=0.5-1.0 (0.3505).
- CE alone (0.6475) is about as good as the hybrid (0.6625); combining them gives +0.03 val / +0.034 Kaggle, so the two scores carry different information.
- Timing on L4: ~35 min/epoch training, then rerank of val (60k pairs) and test (596k pairs).

## Kaggle vs validation

- Kaggle public is ~0.02-0.03 above val for most runs, and the order of methods is the same, except hard negs vs in-batch (see above).

## Model choice

Rule: pretrained models must not be fine-tuned on Amazon data (course rule; TA 2026-11-06: judged per checkpoint, Amazon data in MLM pretraining is fine, Amazon data in retrieval / QA training is not, even as part of a mixture; the model card or training docs must be cited).
- `bert-base-uncased`: **used.** Model card: pretrained on BookCorpus + English Wikipedia with MLM + NSP only. No retrieval / QA training.
- `intfloat/e5-base-v2`: **NOT ALLOWED** (TA ruling 2026-11-13, post "Eligibility of Model: e5-base-v2"): its training data is not publicly documented. All e5 runs were dropped.
- Checkpoints trained for retrieval / QA on MS MARCO (e.g. `intfloat/e5-base` v1, `cross-encoder/ms-marco-*`, `sentence-transformers/msmarco-*`): **not used** until the TA confirms them. Some MS MARCO web passages come from amazon.com pages (full-text search of MS MARCO v1.1 train on the HF dataset viewer: 606 of 82,326 queries have rows matching "amazon.com"), which may fall under "Amazon data as part of a mixture".
- `BAAI/bge-*`: English training list not documented on the card; the BGE data release includes Amazon-Review-Zh -> avoided.
- `mixedbread-ai/mxbai-rerank-*`, `jinaai/jina-reranker-v2-*`, `BAAI/bge-reranker-*`: training data not disclosed or same issue as bge -> avoided.
