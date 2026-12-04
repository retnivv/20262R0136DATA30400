# Experiment log

Validation = 2,000 train queries held out with seed 42 (`utils.train_val_split`), searched against the full 50k catalog.
Kaggle column = public leaderboard Recall@10 (submitted 2026-11-25 to 12-04, file `2021190616_<name>.csv`). Private scores come out after the deadline.

| date | method | setting | val R@1 | val R@10 | Kaggle R@10 |
|---|---|---|---|---|---|
| 2026-11-25 | BM25 | k1=1.2 b=0.75, binary query terms (default) | 0.1300 | 0.3735 | |
| 2026-11-25 | BM25 | + log(1+tf) query weights | 0.1560 | 0.4120 | |
| 2026-11-25 | BM25 | log, k1=2.0 b=0.9 | 0.1880 | 0.4645 | |
| 2026-11-25 | BM25 | log, k1=3.0 b=1.0 (**chosen**) | 0.1995 | 0.4845 | 0.51586 |
| 2026-11-25 | BM25 | log, k1=5.0 b=1.0 | 0.1975 | 0.4865 | |
| 2026-11-27 | dense (e5-base-v2) | mean of 5 review embeddings, max_len 256, zero-shot | 0.1380 | 0.4305 | 0.45311 |
| 2026-11-27 | dense (e5-base-v2) | 5 reviews concatenated, max_len 256, zero-shot | 0.1940 | 0.4755 | 0.47890 |
| 2026-11-27 | FT e5 + LTR | listwise (InfoNCE, tau 0.05), concat query, 3 hard negs, 2 epochs | 0.3105 | 0.6290 | 0.63933 |
| 2026-11-27 | FT e5 + LTR | listwise, 3 hard negs, 4 epochs | 0.3005 | 0.6225 | 0.65948 |
| 2026-11-27 | FT e5 + LTR | pairwise (hinge, margin 0.1), 3 hard negs, 4 epochs | 0.3070 | 0.6170 | 0.63541 |
| 2026-11-27 | FT e5 + LTR | pointwise (BCE), 3 hard negs, 4 epochs | 0.1625 | 0.4425 | 0.46218 |
| 2026-11-27 | FT e5 + LTR | listwise, in-batch negatives only, 4 epochs | 0.2820 | 0.6020 | 0.62735 |
| 2026-11-28 | hybrid | 0.3 z(BM25) + 0.7 z(FT listwise ep4), per-query z-scores | 0.3370 | 0.6840 | **0.70863** |
| 2026-11-28 | hybrid + cross-encoder | e5-base-v2 + [CLS] head, 2 epochs, rerank top-30, z(ce) + 2.0 z(hybrid) | 0.3310 | 0.6870 | 0.70873 |
| 2026-11-28 | cross-encoder only | same model, top-30 reordered by CE score alone (w=0) | 0.0500 | 0.3485 | 0.37878 |

### bert-base-uncased runs (allowed model; AWS run 2026-11-29, `results_1129_2003.zip`)

Fine-tuning: up to 8 epochs, early stopping on val R@10 with patience 2, best epoch kept. Hard negatives from BM25 (k1=3, b=1) top-30.

| date | method | setting | val R@1 | val R@10 | Kaggle R@10 |
|---|---|---|---|---|---|
| 2026-11-29 | dense (bert-base-uncased) | mean of 5 review embeddings, zero-shot | 0.0040 | 0.0225 | 0.01933 |
| 2026-11-29 | dense (bert-base-uncased) | 5 reviews concatenated, zero-shot | 0.0040 | 0.0200 | 0.02336 |
| 2026-11-29 | FT BERT + LTR | listwise, 3 BM25 hard negs, best ep 3 (stopped ep 5) | 0.2115 | 0.5190 | 0.55071 |
| 2026-11-29 | FT BERT + LTR | pairwise, 3 BM25 hard negs, best ep 7 (of 8) | 0.1820 | 0.4895 | 0.51616 |
| 2026-11-29 | FT BERT + LTR | pointwise, 3 BM25 hard negs, best ep 3 (stopped ep 5) | 0.0975 | 0.3455 | 0.36348 |
| 2026-11-29 | FT BERT + LTR | listwise, in-batch negatives only, best ep 8 (of 8) | 0.2240 | 0.5555 | 0.55403 |
| 2026-11-29 | hybrid | 0.3 z(BM25) + 0.7 z(FT BERT listwise neg3) | 0.3090 | 0.6625 | 0.67982 |
| 2026-11-29 | hybrid + cross-encoder | BERT CE, pooled [CLS] head, 2 epochs, top-30, z(ce) + 2.0 z(hybrid) | 0.3400 | **0.6920** | **0.71376** |
| 2026-11-29 | cross-encoder only | same, w=0 | 0.3230 | 0.6475 | 0.67781 |

Val R@10 per epoch (BERT, LR schedule over 8 epochs):

| run | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|---|---|---|---|---|---|---|---|---|
| listwise, 3 hard negs | 0.4640 | 0.4985 | **0.5190** | 0.4905 | 0.5005 | - | - | - |
| pairwise, 3 hard negs | 0.3850 | 0.4170 | 0.4650 | 0.4595 | 0.4660 | 0.4775 | **0.4895** | 0.4850 |
| pointwise, 3 hard negs | 0.3040 | 0.3300 | **0.3455** | 0.3415 | 0.3425 | - | - | - |
| listwise, in-batch only | 0.4465 | 0.5035 | 0.5220 | 0.5365 | 0.5420 | 0.5490 | 0.5465 | **0.5555** |

BERT notes:
- Zero-shot BERT is almost useless (R@10 0.02; random would be 0.0002). Plain BERT never learned that a query and a matching text should be close.
- Unlike e5, BM25 hard negatives hurt BERT: in-batch only 0.5555 > 3 hard negs 0.5190. Train loss with hard negs kept falling (1.13 -> 0.32 by ep 5) while val peaked at ep 3. BM25 put the gold item in its top-31 for only 67% of train queries, and near-duplicate items (variants of the same product) may act as false negatives. Not yet tested.
- In-batch only was still improving at ep 8, so more epochs may help it.
- Pairwise train loss is ~0.001 from epoch 1: margin 0.1 on cosine scores is too easy, so most pairs give no gradient.
- The BERT cross-encoder learns (train loss 1.49 at ep 1 -> 1.30 at ep 2, vs ln 8 = 2.08), unlike the e5 one: CE alone 0.6475 vs 0.3485. CE + hybrid (w=2) 0.6920 is the best allowed result so far and above the e5 hybrid (0.6840).
- The hybrid and CE were built on the listwise-neg3 model; the in-batch model (0.5555) would likely give a better hybrid. Not yet tested.
- Kaggle (2026-12-04): CE + hybrid 0.71376 is the best submission overall, above the e5 runs (0.70873). In-batch vs hard negs is a tie on Kaggle (0.55403 vs 0.55071) although val favours in-batch by 0.04, so the hard-negative effect is unclear. Kaggle is again 0.02-0.03 above val, same method order otherwise.
- Timing on L4: FT ~10.5 min/epoch with hard negs, ~5 min in-batch; CE 35 min/epoch + rerank of val/test.

Val R@10 after each epoch (4-epoch runs, LR decays linearly to 0 over 4 epochs):

| run | ep1 | ep2 | ep3 | ep4 |
|---|---|---|---|---|
| listwise, 3 hard negs | 0.5905 | 0.6075 | 0.6260 | 0.6225 |
| pairwise, 3 hard negs | 0.5630 | 0.5865 | 0.6150 | 0.6170 |
| pointwise, 3 hard negs | 0.4275 | 0.4370 | 0.4480 | 0.4425 |
| listwise, in-batch only | 0.5895 | 0.5835 | 0.5930 | 0.6020 |

## BM25 notes

- Doc = title + store + features + description. Dropping description hurt (0.3540 vs 0.3735 at default params).
- Repeating the title 2-3x did not help (0.3745 / 0.3680).
- Small b (0.5) was clearly worse; long docs need full length normalization.
- Higher k1 helped up to ~3, then flat. Picked k1=3.0 b=1.0 rather than 5.0 since the gap is within noise (4 queries out of 2,000).

## Dense / fine-tuning notes

- Zero-shot e5 is below tuned BM25 (0.4755 vs 0.4845). Concatenating the 5 reviews beats averaging 5 separate embeddings (0.4755 vs 0.4305).
- Listwise fine-tuning: 563 steps/epoch at bs 32, ~10 min/epoch on one L4; whole run incl. negative mining and test encoding 26.5 min. Loss 2.93 (step 50) -> 0.75 (end of epoch 2), still going down.
- 4 epochs did not beat 2 epochs for listwise (0.6225 vs 0.6290, within noise; SE ~0.011). Train loss kept falling (0.52 at ep 4) while val R@10 flattened after ep 3.
- Listwise >= pairwise > in-batch-only >> pointwise. Hard negatives add ~0.02 (0.6225 vs 0.6020).
- Pointwise is even below zero-shot e5 (0.4425 vs 0.4755): BCE pushes each score to an absolute 0/1 target instead of ranking the gold item above the others for the same query.
- Timing on L4: ~10 min/epoch with 3 hard negs, ~5 min/epoch in-batch only; per-epoch eval ~2-3 min.

## Hybrid / cross-encoder notes

Hybrid alpha sweep on val (alpha = weight of BM25):

| alpha | 0 (dense) | 0.1 | 0.2 | **0.3** | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 (BM25) |
|---|---|---|---|---|---|---|---|---|---|
| R@10 | 0.6225 | 0.6650 | 0.6830 | **0.6840** | 0.6630 | 0.6365 | 0.6060 | 0.5425 | 0.4845 |
| R@100 | 0.9180 | 0.9410 | 0.9500 | 0.9510 | 0.9470 | 0.9275 | 0.9135 | 0.8835 | 0.8415 |

- BM25 and the fine-tuned dense model make different mistakes: mixing them adds +0.06 val / +0.05 Kaggle over dense alone.
- Candidate recall of the hybrid at alpha 0.3: R@30 = 0.8315, R@50 = 0.8890, R@100 = 0.9510. This is the ceiling for any reranker of the top-30 / top-100.
- Timing: hybrid incl. item encoding and train/val/test candidates ~5 min.

Cross-encoder (failed run):
- Train loss stayed at ~2.07 for both epochs, which is ln 8 = 2.079, the loss of a uniform guess over a group of 8. The model did not learn to tell the gold item from its hard negatives.
- CE alone on the top-30: val R@10 0.3450 (ep 1) -> 0.3485 (ep 2). Shuffling the top-30 at random would give about 0.8315 x 10/30 = 0.277, so it is barely above chance.
- w sweep (z(ce) + w z(hybrid)): w=0 0.3485, 0.25 0.4875, 0.5 0.5865, 1.0 0.6635, 2.0 0.6870. Val kept rising with the hybrid weight, i.e. the CE only adds noise; at w=2 the ranking is almost the hybrid's.
- Likely causes (not yet tested): e5 is trained with mean pooling, so its [CLS] output is not a trained feature and the new head starts from nothing; lr 2e-5 for a randomly initialised head; only hard negatives from the start; 4 queries per step.
- Cost: training 2 x ~35 min, test rerank of 596k pairs 40 min on one L4.

## Kaggle vs validation

- Kaggle public is ~0.01-0.04 above val for every run; the ranking of methods is the same except listwise 2 vs 4 epochs.
- Listwise 4 epochs: val 0.6225 < 0.6290 (2 epochs), but Kaggle 0.65948 > 0.63933. Both gaps are within noise (val SE ~0.011, public is only part of the test set), so treat the two as roughly tied; 4 epochs is the current best submission.

## Dense model choice

Rule: pretrained models must not be fine-tuned on Amazon product data.
- `intfloat/e5-base-v2`: **NOT ALLOWED.** TA ruling on the course board (2026-11-13, post "Eligibility of Model: e5-base-v2"): only models whose training data is publicly documented may be used, and e5-base-v2's is not (the v2 card only points to the E5 paper, which describes the v1 models; the author says v2 used "larger and more diverse" pairs without naming them). The earlier note here took the v1 data list from the paper (Table 9) for v2, which was wrong. Every dense / fine-tuning / hybrid / rerank run above that starts from e5-base-v2 must be redone with an allowed model and cannot be the final submission.
- `BAAI/bge-*`: English training list not documented on the card; the BGE data release includes Amazon-Review-Zh -> avoided.
- `cross-encoder/ms-marco-MiniLM-L6-v2` (reranker): model card says it was trained on the MS MARCO Passage Ranking task only (`datasets: sentence-transformers/msmarco`); MS MARCO is Bing queries + web passages. Base MiniLM is a distilled general-domain BERT. -> used.
  - Caveat checked 2026-11-29: MS MARCO is general web search data, but some of its web passages come from amazon.com pages (AWS docs, seller pages, best-seller list pages). Full-text search of MS MARCO v1.1 train on the HF dataset viewer: 606 of 82,326 queries have rows matching "amazon.com". It is not an Amazon product/review dataset, and e5-base-v2 (used above) was fine-tuned on the same MS MARCO data, so both models are in the same position. To be raised with the TA together with the other data questions. Picked over L12-v2 because the card lists the same MS MARCO dev MRR@10 (39.01 vs 39.02) at twice the speed.
- `mixedbread-ai/mxbai-rerank-*`, `jinaai/jina-reranker-v2-*`: training data not disclosed on the card -> avoided. `BAAI/bge-reranker-*`: same reason as bge above -> avoided.
