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
| 2026-12-09 | self-training round 1, bi-encoder | listwise neg3 retrained on train + 2,975 pseudo pairs, best ep 3 | 0.2615 | 0.5465 | 0.59069 |
| 2026-12-09 | self-training round 1, hybrid | 0.2 z(BM25) + 0.8 z(round-1 bi) | 0.3120 | 0.6480 | 0.68043 |
| 2026-12-09 | self-training round 1, CE + hybrid | CE retrained on train + pseudo, top-30, w=1.0 | 0.3500 | 0.6770 | 0.72232 |
| 2026-12-09 | self-training round 1, CE only | same, w=0 | 0.3250 | 0.6490 | 0.67730 |
| 2026-12-09 | **self-training final** | CE retrained on train + pseudo, round-0 hybrid top-100, z(ce) + 2.0 z(hyb) | 0.3480 | **0.7000** | **0.72575** |
| 2026-12-09 | self-training final, CE only | same, w=0 | 0.3260 | 0.6395 | 0.66250 |
| 2026-12-10 | BM25 + train reviews on train items | probe, k1=3 b=1, log query | | 0.2730 | 0.55373 |
| 2026-12-10 | self-training final + review BM25 | + 1.0 z(BM25 with train reviews) over top-100 | | n/a | **0.73270** |
| 2026-12-10 | LTR combiner, metadata-side scores | `src/ltr_fuse.py`, gradient-boosted trees on val (5-fold) | | 0.6935 | 0.72383 |
| 2026-12-10 | LTR combiner, all features (incl. memory flag) | same, memory simulated on val | | 0.8270 (sim) | 0.52442 (full) / 0.54527 (sim) |
| 2026-12-10 | LTR combiner, robust | scores only, monotone, top-100 | | 0.7735 (sim) | 0.73229 (full) / 0.72907 (sim) |
| 2026-12-11 | **best + hubness reduction** | 0.73270 pipeline + inverted softmax over the test pool, tau 2, lam 0.5 (`src/probes/hub_submit.py`) | | 0.7010 (val+test pool) | **0.75556** |
| 2026-12-12 | late interaction (ColBERT-style), pilot | `src/colbert.py`, review chunks <= 510, first 4,000 train queries, 3 epochs, reranks the hybrid_c510 top-30, late score alone | 0.1915 | 0.5695 | not scored on test |
| 2026-12-12 | late interaction + hybrid, pilot | same, z(late) + 2.0 z(hybrid) | 0.3050 | 0.6700 | not scored on test |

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

## Pseudo-label analysis (2026-12-05, `src/pseudo_label_analysis.py`, CPU, no test labels used)

Confidence of the best pipeline (CE + hybrid, w=2) on its rank-1 item, measured the same way on val (gold known) and test (count only). Val R@1 of the pipeline is 0.340, so most rank-1 items are wrong unless filtered.

| rule | val coverage | val precision of rank 1 | test queries passing | expected right / wrong on test |
|---|---|---|---|---|
| margin (rank1 - rank2 of the final z-score) >= 2 | 44.0% | 55.7% | 8,351 | ~4,650 / ~3,700 |
| margin >= 4 | 22.9% | 74.8% | 4,075 | ~3,050 / ~1,025 |
| margin >= 6 | 12.1% | 90.1% | 2,204 | ~1,985 / ~220 |
| softmax share of rank 1 >= 0.99 | 15.2% | 90.1% | 2,700 | ~2,430 / ~270 |
| CE alone and hybrid alone agree on rank 1 | 31.8% | 67.4% | 6,073 | ~4,090 / ~1,980 |
| agree & margin >= 3 & one query per item | 21.8% | 80.0% | 3,879 | ~3,100 / ~780 |
| agree & margin >= 5 & one query per item | 14.5% | 90.7% | 2,590 | ~2,350 / ~240 |

- Precision rises steeply only above margin ~2; below that the rank-1 item is right 10-22% of the time regardless of the margin.
- "Agree" (two different scorers pick the same item) is a strong filter on its own (67% vs 34% overall).
- Rank-1 item shared by several queries: val 3.1%, test 25.3%. Expected, since test has 10x more queries over the same catalog; keeping only the most confident query per item costs little precision-wise and removes duplicates.
- At ~90% precision about 2,600 test queries (13%) get a label, i.e. +14% on top of the 18,000 real train pairs. These queries are already ranked right, so any gain has to come from the retrained model generalising to the other queries.

## Category signal (2026-12-09, `src/category_signal.py`, CPU ~1 min, val only)

Idea (lecture 11 "infusing user-interested aspects", lecture 5 classification): predict the category of the reviews and of every catalog item, and boost candidates whose category agrees. Two TF-IDF (1-2 gram) + SGD logistic classifiers over the 500 leaf paths, trained on the train split only:

| classifier | val accuracy |
|---|---|
| reviews -> leaf category | acc@1 0.650, acc@5 0.901 |
| item metadata -> leaf category (val gold items, never seen in training) | acc@1 0.793 |

Train-split items keep their true category. Category score `cat = log sum_c p_q(c) p_i(c)` (leaf, or summed to level 1/2/3), added as `+ w * cat` to the hybrid top-100 score and to the final top-30 score `z(ce) + 2 z(hyb)`. w is picked on one half of val and scored on the other half ("held-out").

| category score | hybrid R@10 (held-out) | hybrid R@50 at best w | final R@10 (held-out) |
|---|---|---|---|
| none (baseline) | 0.6625 | 0.8725 | 0.6920 |
| predicted query category, leaf (raw log-prob) | 0.6620 | 0.8725 | 0.6920 |
| predicted, level 1 / 2 / 3 | 0.6620 | 0.8725 | 0.6920 |
| **oracle**: true query category, leaf | 0.6750 | 0.8900 | 0.6950 |
| oracle, level 1 / 2 / 3 | 0.6580-0.6630 | 0.8725-0.8755 | 0.6910-0.6920 |

(z-scoring the category score instead of the raw log-prob: same picture, oracle leaf 0.6660 / final 0.6920.)

Why it does not help (final top-10 on val, item category = true or predicted):
- 66.7% of the wrong items in the top-10 already have the gold item's leaf category (a lower bound, the item classifier is 79% accurate).
- When rank 1 is wrong, it is in the gold leaf 72.1% of the time and in the gold top-level category 95.6% of the time.
- So the text matching already finds the right category. The errors are confusions between products of the same category (substitutes), which a category signal cannot separate. Even a perfect query category adds at most +1.3 points to the hybrid and +0.3 to the final pipeline.
- Decision: no GPU time on category multi-task learning. Better targets are signals that separate items inside a category (store/brand, attributes such as size/colour/model numbers, the reranker itself).

## Self-training (AWS 2026-12-09, commit f1474de, `bash run_self_train.sh data`, `results_1209_2240.zip`; Kaggle 2026-12-10)

Loop (`src/self_train.py`): score val + test with the current pipeline, take pseudo labels (CE and hybrid agree on rank 1, one query per item, margin of the final z-score >= m, m = smallest value giving >= 90% rank-1 precision on val), retrain the bi-encoder from `bert-base-uncased` on train + pseudo, rebuild the hybrid, retrain the CE from `bert-base-uncased`, repeat while val R@10 improves (max 3 rounds). The final CE is trained on train + the pseudo labels of the best round and picks depth 30/50/100 and w on val. Pseudo labels use predicted items only; no test label is known or estimated.

- Round 0 reproduces the 11-29 pipeline byte for byte (`st_r0_hyb.csv` == `hybrid_bert.csv`, `st_r0_ce.csv` == `rerank_bert.csv`).
- Pseudo labels from round 0: margin >= 4.75 -> val precision 90.2%, 282 val + 2,693 test queries (~264 expected wrong on test).

| step | round 0 val / Kaggle | round 1 val / Kaggle |
|---|---|---|
| bi-encoder | 0.5190 / 0.55071 | 0.5465 / 0.59069 |
| hybrid | 0.6625 / 0.67982 | 0.6480 / 0.68043 |
| CE only | 0.6475 / 0.67781 | 0.6490 / 0.67730 |
| CE + hybrid | 0.6920 / 0.71376 | 0.6770 / 0.72232 |

- Round 1 val R@10 dropped (0.692 -> 0.677), so the loop stopped and the final CE used the round-0 candidates. Kaggle moved the other way (0.71376 -> 0.72232).
- The round-1 bi-encoder is clearly better alone (+0.028 val, +0.040 Kaggle), but the hybrid with BM25 gains nothing on val (best alpha fell from 0.3 to 0.2).
- Final CE (train + pseudo, round-0 hybrid candidates), val R@10 by depth at the best w: 30 -> 0.6950, 50 -> 0.6980, **100 -> 0.7000**. A deeper candidate list only helps a little because the CE alone gets worse with depth (w=0: 0.653 / 0.6465 / 0.6395); the hybrid weight keeps it in check.
- Val vs Kaggle: val is 2,000 queries (std. error of R@10 ~0.010), so the round-1 drop of 0.015 on val is ~1.5 standard errors. Kaggle public averages many more queries. Treat the stopping decision as uncertain; the round-1 pipeline may not actually be worse.
- Timing on L4: total ~7 h (round 0 scoring ~50 min, round 1 bi-encoder 5 epochs + hybrid + CE ~2 h, final CE + top-100 rerank of test 1.99M pairs ~4 h).

## Data-structure probes (2026-12-10, CPU, `src/probes/*.py`, args: repo dir, results `outputs/` dir)

Question: test answers can be train items (TA 2026-11-15). How much, and can the train reviews of those items help?

- `structure_check.py`: share of the final pipeline's test rank-1 items that are train gold items rises with confidence: 0.43 (margin < 1) -> 0.51 (margin >= 6). A uniform draw from the catalog would give 0.40. So train items are at least as common among test answers as chance, likely more. On val, removing the 18k train-split items from the candidates would give R@10 0.777 (val gold is never a train-split item), but this does not carry over to test.
- No leak: no exact review text shared between test and train, query order is unrelated to item position (Spearman 0.013), train items are spread evenly over the catalog.
- `review_aug_probe.py`: BM25 (k1=3, b=1) with the 5 train reviews appended to each train item's text. Val R@10 0.4845 -> 0.2730 (val gold items have no reviews, so the review-rich train items crowd them out), but Kaggle 0.51586 -> **0.55373**. The train items among the test answers must gain a lot to outweigh that.
- `review_match_probe.py`: review-to-review BM25 (test query vs 18k train-split review sets). Only ~8% more test queries than val queries have a clear best match (above the 90% null quantile: test 17.4% vs 10%). Different review sets of the same product share few exact words.
- `fuse_probe.py`: final pipeline score + w z(review-augmented BM25) over its top-100. Kaggle: w=1 **0.73270** (best so far), w=2 0.72817, w=4 0.70339. Not checkable on val (no val item has reviews).
- `review_memory_sim.py`, a val stand-in for "the gold item has other reviews": query = reviews 3-5 of each val instance; reviews 1-2 of 40% of val gold items and of all train-split items are appended to the item text. BM25 R@10: gold item with reviews 0.343 -> **0.530**, gold item without 0.343 -> 0.283, overall 0.343 -> 0.387 (+0.044). This matches the Kaggle change of the real setting (+0.038), so the stand-in can be used to tune how train reviews are used. The loss on items without reviews comes from review-rich items crowding them out; a separate, calibrated review score should avoid most of it.
- Review-to-review only (same split idea, 18k train-split items, 2000 instances): R@10 0.39-0.44 from 2-3 reviews, comparable to metadata BM25, so other reviews of the same product are a strong, separate signal.
- `review_input_probe.py`, how to turn the 5 reviews into a BM25 query (val R@10, k1=3 b=1): concat 0.4845 (current); noise removed (`[[VIDEOID]]`, `<br>`, URLs) 0.4855; one search per review fused by raw-score sum 0.4670, z-score sum 0.4455, RRF 0.4245; concat + per-review ensemble 0.4845; dropping reviews rated <= 2 0.4570, <= 3 0.4410; down-weighting 1-2 star reviews 0.4475. Concat wins: words repeated across reviews add evidence, and low-rated reviews still name the product. Cutting the concat query to its first 100 / 200 / 295 words: 0.3365 / 0.4315 / 0.4535, so the bi-encoder's 384-token cut (~295 words) likely costs a few points; worth testing longer or chunked queries on GPU.
- `field_ablation.py`, BM25 val R@10 by catalog field: title 0.3995, store 0.0510, features 0.3210, description 0.2240 (alone, empty for 40% of items); title + store 0.4080, title + features 0.4595, title + store + features 0.4710, all four 0.4845. Title is the strongest single field, features add +0.06 on top of it, description another +0.014.
- `review_units_probe.py` (val, real `bert-base-uncased` tokens):
  - Query of 5 reviews: median 370 tokens, p90 934; 47% exceed 384, 31% exceed 512, 8% exceed 1024. Cutting at 384 drops 37% of all query tokens, at 512 27%.
  - Single review: median 63 tokens, p90 207, p99 580; 93% fit in 256. Encoding reviews one by one keeps nearly everything.
  - Item text is cut too: gold item text median 263 tokens, 52% exceed the 256-token item limit.
  - Reviews almost never copy item sentences: median 19% of a review sentence's words appear in the gold item text; 0.6% of sentences have >= 80%.
  - Attribute units: 35% of queries mention a number+unit (14 oz, set of 6, ...), and the gold item shares one in only 35% of those (reviews also say "2 of the six", "after 3 months"). Colour: 40% mention, 40% agree. Material: 52% mention, 64% agree. An attribute-match bonus on the final top-100 does not help (held-out halves: +0.001 to +0.003 at best, within noise).
- `two_axis_probe.py` (same val stand-in, item text incl. title; R@10 all | gold has reviews | gold has none):
  - metadata only 0.398 | 0.401 | 0.396; memory appended to the item text 0.427 | 0.569 | 0.326.
  - Two separate BM25 axes (reviews <-> metadata, reviews <-> memory reviews) with hand-set fusion are worse than appending: z(meta) + w max(z(review) - t, 0) best 0.408; bonus for the top-k review matches only, best 0.420 (k=3, w=0.5). The two scores are not on one scale, and every item with memory gets an extra chance, so items without memory are crowded out (0.04-0.34). A learned combiner (learning to rank with a "has memory" feature, trained on a split-review simulation) is needed rather than fixed weights.
  - Cutting the item text to its first 200 / 300 / 400 words: 0.401 / 0.401 / 0.403 vs full 0.398. The front of the item text (title, first features) carries the signal, so the 256-token item cut is not a big loss for BM25.
- LTR combiner (`src/ltr_fuse.py`, 2026-12-10, CPU ~6 min). Candidates: hybrid top-100 + memory top-20. Trained on the 2,000 val queries with the split-review memory simulation, 5-fold CV; test memory = all 20k train items ("sim": 2 memory reviews vs query reviews 3-5, "full": 5 vs 5).

  | combiner | val R@10 all / gold has memory / none | Kaggle |
  |---|---|---|
  | z(ce) + 2 z(hyb) | 0.7000 / 0.7228 / 0.6836 | 0.72575 |
  | + 1.0 z(appended BM25) | 0.7635 / 0.9116 / 0.6569 | 0.73270 |
  | LTR, metadata-side scores only | 0.6935 / 0.7168 / 0.6767 | 0.72383 |
  | LTR, all features | 0.8270 / 0.9247 / 0.7567 | 0.52442 / 0.54527 |
  | LTR, robust (scores only, monotone, top-100) | 0.7735 / 0.9092 / 0.6758 | 0.73229 / 0.72907 |

  - The full-feature LTR collapses on Kaggle. On val, "item has memory" almost means "train-split item", and those are never the val answer unless the memory match is strong, so the model learns to push train items down. Its test rank-1 is a train item only 6-9% of the time (0.45-0.50 for the other runs), while many test answers are train items.
  - Even the robust LTR gains +0.07 on the simulation but nothing on Kaggle. The simulation overstates the memory signal by a lot: appending memory gives +0.064 on the simulated val but +0.007 on Kaggle. Likely reason (not verified): the simulated memory reviews come from the same 5-review instance as the query, and reviews sampled together are more alike than two separate review sets of the same item. Conclusion: the split-review simulation cannot be used to tune how much to trust train reviews; Kaggle is the only check, and the memory gain so far is ~+0.007.
- `dual_softmax_probe.py` (inverted softmax over val + test top-100 lists, against items that many queries score highly): best val R@10 0.7085 at tau 2, lam 0.25 (+0.0085, within noise). Not pursued.

## GPT-4o mini synthetic reviews (2026-12-10, metadata-only prompts, `src/gpt_synth_reviews.py`, `src/probes/synth_review_pilot.py`)

Idea: give every catalog item buyer-style reviews written from its metadata only (no review text in prompts, no review statistics), so all items have "reviews" and the effect can be measured honestly on val. Pilot: 200 val queries (random, seed 42) x their current top-15 candidates = 2,876 items, 60 items per call, 3 reviews per item. Score: current best `z(ce) + 2 z(hyb)` plus `w z(BM25)` within the top-15, compared only over candidates that have synthetic reviews.

| prompt | calls | items covered | short outputs | median words | best "syn only" fusion: R@10 / MRR (base) |
|---|---|---|---|---|---|
| v1: 15-60 words | 48 | 2,475 (86%) | 8 calls stopped at ~10 items | 22 | 0.674 / 0.458 (0.663 / 0.452, 181 queries) |
| v2: 30-80 words, "return all N" | 48 | 2,876 (100%) | 0 | 28 | 0.660 / 0.450 (0.670 / 0.458, 200 queries) |

- Plain item-text BM25 added the same way (control) does not help either (v2: best 0.685 / 0.453). Item text + synthetic reviews: 0.675 / 0.448.
- The v1 gain (+0.006 MRR, 20 up / 13 down) disappears with full coverage in v2: noise. Synthetic reviews restate the metadata (no new facts); invented use cases are generic. 96% of the strongly negative reviews sit in position 3 (fixed pattern even with "any order" in v2).
- Decision: no full-catalog generation. GPT calls used: 102 / 1,000 (6 failed 401 attempts counted), logs in `llm_logs/`.

## Cross-encoder truncation by query length (2026-12-11, val, self-training final CE)

| query length (bert tokens) | n | hybrid R@10 | CE alone R@10 | CE - hybrid | CE + hybrid |
|---|---|---|---|---|---|
| <= 250 (fits) | 531 | 0.612 | 0.606 | -0.006 | 0.635 |
| 250-450 | 698 | 0.665 | 0.668 | +0.003 | 0.709 |
| 450-700 | 421 | 0.686 | 0.663 | -0.024 | 0.734 |
| > 700 | 350 | 0.706 | 0.606 | **-0.100** | 0.740 |

- Where the val gold sits in the final ranking: R@10 0.700, ranks 11-20 0.082, 21-50 0.112, 51-100 0.045, outside top-100 0.062. Most of the loss is inside the reranked list.
- Kept by the current CE input (concat, 512, longest_first; deberta tokens): reviews 54%, item 75%; 2 of 5 reviews cut or dropped per query on average. Reviews packed into <= 320-token chunks keep 91% of review tokens (2.03 chunks per query).

## Local GPU A/B of cross-encoder inputs (2026-12-11, RTX 4060 Laptop 8 GB, `src/probes/ce_ab_local.sh` + `ce_ab_local_d.sh`)

Same budget for every arm: first 4,000 train queries, 1 epoch, group 8 (negatives from hybrid top-30), val top-30, no pseudo labels. Speed on this GPU (512 tokens, 32 sequences per step): bert-base 44 seq/s train, 150 seq/s inference; deberta-v3-base 17 / 53; deberta-v3-large does not fit (10.2 GB, 1 seq/s).

| arm | model | query input | CE alone R@10 | CE + hybrid R@10 (w) |
|---|---|---|---|---|
| (hybrid only) | | | | 0.6625 |
| a | bert-base-uncased | concat, 512 cut | 0.6085 | 0.6720 (2) |
| b | bert-base-uncased | review chunks <= 320 tokens, logsumexp | **0.6505** | **0.6845** (2) |
| c | deberta-v3-base | concat, 512 cut | loss nan from step 100; stopped (cause: weights loaded as fp16, fixed with `self.float()`) | |
| d | deberta-v3-base | review chunks, gradient checkpointing | cancelled (same nan expected) | |

By query length (bert tokens; CE alone / CE + hybrid):

| arm | <=450 (n=1229) | 450-700 (n=421) | >700 (n=350) |
|---|---|---|---|
| hybrid only | 0.642 | 0.686 | 0.706 |
| a concat | 0.603 / 0.653 | 0.627 / 0.705 | 0.606 / 0.700 |
| b chunks | 0.614 / 0.653 | 0.684 / 0.727 | 0.740 / 0.746 |

Chunks fix the long-query loss (CE alone +13.4 points on >700 tokens) and help overall (+4.1 CE alone, +1.2 with hybrid). Val scoring after training was very slow (GPU memory 7.9/8 GB, spill suspected); arm c took over 2 h to score 48k pairs.

### Test-time augmentation on arm b (2026-12-11, `src/probes/tta_local.sh`, stopped after 2 orders: laptop on battery)

No retraining; the arm-b model scores val top-30 with the reviews in another seeded order per query (pass 0 = original order, reproduces arm b exactly).

| CE scores | CE alone R@10 | CE + hybrid R@10 (w) |
|---|---|---|
| order 0 (= arm b) | 0.6505 | 0.6845 (2) |
| order 1 | 0.6430 | 0.6875 (2) |
| mean of orders 0-1 | 0.6555 | 0.6890 (1) |

The CE top-1 changes for 29.8% of queries between the two orders, so the model is order-sensitive; averaging two orders adds +0.3 to +0.5 points, close to the noise level of 2,000 queries. One scoring pass took 693-829 s on the laptop GPU after the memory fix.

### AWS pilots (2026-12-11, `run_pilots.sh`, L4; first 4,000 train queries, 1 epoch, review chunks <= 320, val top-30)

| arm | change vs pilot_b | CE alone R@10 | CE + hybrid R@10 (w) | R@1 |
|---|---|---|---|---|
| (hybrid only) | | | 0.6625 | 0.309 |
| pilot_b | baseline (same settings as local arm b) | 0.6605 | 0.6945 (1) | 0.354 |
| pilot_hn4 | 4 of 7 negatives from hybrid ranks 1-10 | 0.6415 | 0.6890 (1) | 0.349 |
| pilot_shuf | review order shuffled, one review dropped with p 0.3 | 0.6515 | 0.6915 (1) | 0.353 |
| pilot_clean | markup removed (<br />, [[VIDEOID]], URLs, entities; [[ASIN]] -> name) | 0.662 | 0.694 | |
| pilot_deb | microsoft/deberta-v3-base instead of bert-base (run 2, `results_1211_0457.zip`) | 0.6355 | 0.6890 (2) | 0.350 |

Run-to-run noise: local arm b and pilot_b share every setting except GPU and eval batch size and differ by 1.0 point, so differences under ~1 point are not resolved at this scale. Harder negatives hurt the CE alone by 1.9 points (rejected); shuffle/drop and text cleaning show no gain (not adopted for now).

TTA on pilot_b (4 review orders): single orders give CE + hybrid 0.6920-0.6965; the mean of 2 / 3 / 4 orders gives 0.6890 / 0.6950 / 0.6955, CE alone 0.6635 / 0.6690 / 0.6715 (vs 0.6605). Averaging helps the CE alone (+1.1) but not the fused score, at 4x the scoring time: not used. The CE top-1 changes for 29-32% of queries between orders.
By query length (CE alone / CE + hybrid), pilot_b: <=450 0.620/0.660, 450-700 0.694/0.729, >700 0.763/0.774 (hybrid alone 0.642 / 0.686 / 0.706).
Both DeBERTa arms failed at start: protobuf runtime 6.33.6 on SageMaker is older than the 7.36.1 gencode of sentencepiece's model file, so transformers fell back to a tiktoken reader and stopped. Fixed in the cell (protobuf >= 7.36.1, tokenizer loaded before the jobs).

Run 2 (2026-12-11 12:41-14:05 KST, `results_1211_0457.zip`): pilot_deb only; pilot_debL was stopped right after loading (decided from the deb loss curve, see decision log D12).
- pilot_deb train loss stayed at ln 8 = 2.08 (chance for a group of 8) for 500 of the 1,000 steps, then fell fast: 1.93 / 1.68 / 1.63 / 1.58 / 1.63 at steps 600-1000 (bert-base 1.68 / 1.53 / 1.59 / 1.46 / 1.66). bert started falling from step 100.
- Val: CE alone 0.6355 (bert 0.6605, -2.5), CE + hybrid 0.6890 (bert 0.6945, -0.55), CE-alone R@1 0.272 (bert 0.3085). By length, CE alone / CE + hybrid: <=450 0.608/0.662, 450-700 0.653/0.727, >700 0.711/0.740 (bert 0.620/0.660, 0.694/0.729, 0.763/0.774). The gap is largest on long queries (CE alone -5.2 on >700).
- Speed on L4: 2.8 s/step training (bert 0.79, 3.5x), val scoring 119k pairs in ~29 min.

Run 3 (2026-12-11 18:50-22:35 KST, `run_bi_c510.sh`, `results_1211_1335.zip`): bi-encoder `ft_bert_c510` (review chunks <= 510, full train; best epoch 2 of 4, dense val R@10 0.477 / **0.5325** / 0.5265 / 0.5065, early stop), its hybrid `hybrid_c510` (a=0.3), then 2-epoch CE pilots (first 4,000 train queries, chunks <= 320, val top-30, 34 min each on L4).

| run | candidates | change | CE alone | CE + hybrid (w) | <=450 / 450-700 / >700 (CE + hybrid) |
|---|---|---|---|---|---|
| (hybrid only) | hybrid_bert | | | 0.6625 | 0.642 / 0.686 / 0.706 |
| (hybrid only) | hybrid_c510 | | | 0.6640 | 0.634 / 0.705 / 0.720 |
| ep2_old_b2 | hybrid_bert | baseline | 0.6600 | 0.6970 (0.5) | 0.664 / 0.736 / 0.766 |
| ep2_c510_b2 | hybrid_c510 | baseline | 0.6555 | 0.6965 (1) | 0.657 / 0.734 / 0.791 |
| ep2_c510_shuf2 | hybrid_c510 | review order shuffled every time | 0.6555 | 0.6970 (1) | 0.658 / 0.743 / 0.777 |
| ep2_c510_hn3f2 | hybrid_c510 | 3 of 7 negatives from ranks 1-10, near-duplicate titles (Jaccard >= 0.5) skipped | **0.6660** | **0.7025** (1) | 0.671 / 0.722 / 0.789 |

Candidates (val R@1 / 10 / 30 / 50 / 100): hybrid_bert 0.3090 / 0.6625 / 0.8115 / 0.8725 / 0.9380, hybrid_c510 0.3000 / 0.6640 / 0.8190 / 0.8815 / 0.9355.
- New vs old candidates: same end to end (0.6965 vs 0.6970). The new ones help queries over 700 tokens (+2.5 after the CE) and lose 0.7 on queries up to 450 tokens. Kept for design reasons (no review is cut anywhere), decision log D10.
- Shuffling at 2 epochs: no change (0.6970 vs 0.6965); CE-alone R@1 0.328 vs 0.310.
- Harder negatives with near-duplicates skipped: +1.05 CE alone, +0.6 fused, at the noise limit. Without the duplicate filter (pilot_hn4, 4 of 7 from ranks 1-10) the CE alone lost 1.9.

## Bi-encoder query modes (2026-12-11, laptop RTX 4060, `src/probes/biencoder_local.sh`, `outputs/bi/`)

Same budget for every arm: bert-base-uncased, first 4,000 train queries, 3 epochs, batch 32, listwise loss with in-batch + 3 BM25 hard negatives, item text 256 tokens, val n=2000. Hybrid = a z(BM25 k1=3 b=1) + (1-a) z(dense), best a shown (0.3 for all four). 18-24 min per arm.

| mode | query input | dense R@1 / R@10 / R@30 / R@100 | hybrid R@10 / R@30 / R@100 |
|---|---|---|---|
| concat (current) | reviews joined, cut at 384 | 0.160 / **0.4215** / **0.6055** / **0.790** | **0.6125** / **0.7845** / **0.913** |
| mean | each review alone (256), vectors averaged | 0.121 / 0.3510 / 0.5380 / 0.7505 | 0.5920 / 0.7655 / 0.9105 |
| review_lse | each review alone, scores pooled by logsumexp (tau 0.05) | 0.096 / 0.3035 / 0.4680 / 0.6915 | 0.5545 / 0.7465 / 0.8970 |
| chunks | whole reviews in <= 320-token chunks, logsumexp | 0.1435 / 0.4085 / 0.5785 / 0.790 | 0.6040 / 0.7765 / **0.913** |

For reference, the full model (18,000 train queries, best epoch 3 of 5): dense R@10 0.519, hybrid 0.6625 / 0.8115 / 0.938.

Dense R@10 by query length (bert tokens, `val_top10.json`):

| mode | <= 384 (n=1050) | 384-700 (n=600) | > 700 (n=350) |
|---|---|---|---|
| concat | **0.432** | **0.438** | 0.360 |
| mean | 0.326 | 0.377 | 0.383 |
| review_lse | 0.281 | 0.318 | 0.346 |
| chunks | 0.422 | 0.393 | **0.394** |

- No mode beats concat overall. Encoding reviews separately (mean, review_lse) loses a lot on short and mid queries; review_lse is worst.
- chunks is within noise of concat overall but trades: +3.4 on queries over 700 tokens, -4.5 on 384-700 (concat sees one 384-token text there, chunks splits it in two 320-token pieces). Bucket sizes are 350-1050, so these per-bucket differences are suggestive, not settled.

Round 2 (same budget, 16:09-17:36, `outputs/bi/runner2.log`): one change at a time on top of concat.

| arm | change | dense R@10 / R@30 / R@100 | hybrid R@10 / R@30 / R@100 (a=0.3) | time |
|---|---|---|---|---|
| concat (round 1) | query 384, item 256 | 0.4215 / 0.6055 / 0.790 | 0.6125 / 0.7845 / 0.913 | 18 min |
| concat_q512 | query cut at 512 | 0.4340 / 0.6115 / 0.800 | 0.6130 / 0.7815 / 0.913 | 19 min |
| concat_p512 | item cut at 512 | 0.4165 / 0.5920 / 0.7895 | 0.6155 / 0.7880 / 0.913 | 30 min |
| concat_aug | review order shuffled, one dropped with p 0.3 (training only) | 0.4170 / 0.5985 / 0.7875 | 0.6080 / 0.7820 / 0.910 | 16 min |
| chunks_c510 | chunks of <= 510 tokens (one chunk up to 510) | 0.4255 / **0.6130** / **0.814** | **0.6145** / 0.7850 / **0.916** | 22 min |

Dense R@10 by query length:

| arm | <= 384 | 384-700 | > 700 |
|---|---|---|---|
| concat | 0.432 | 0.438 | 0.360 |
| concat_q512 | 0.442 | 0.457 | 0.371 |
| concat_aug | 0.434 | 0.422 | 0.357 |
| chunks (320) | 0.422 | 0.393 | 0.394 |
| chunks_c510 | 0.430 | 0.427 | **0.409** |

- Retraining noise: queries <= 384 tokens get exactly the same input in concat and concat_q512, yet their dense R@10 differs by 1.0 point.
- chunks_c510 keeps the long-query gain of chunks (+4.9 on > 700) without the mid-length loss, and has the best dense R@100 (+2.4). After fusion with BM25 every round-2 arm is within 0.4 points of concat: BM25 already sees the words of the cut tail.
- Conclusion: no change to the bi-encoder is worth a full retrain on these numbers; the current concat model and its candidates stay.
- Later decision (user, 12-11 evening): switch to chunks_c510 anyway (no loss, better dense, no truncation in either stage); see decision log D10.

Round 3 on chunks_c510 (18:02-18:40):

| arm | change | dense R@10 / R@30 / R@100 | hybrid R@10 / R@30 / R@100 (a=0.3) |
|---|---|---|---|
| chunks_c510 | 3 BM25 hard negatives + in-batch | 0.4255 / 0.6130 / 0.814 | **0.6145 / 0.7850 / 0.916** |
| chunks_c510_shuf | + review order shuffled (nothing dropped) | 0.4340 / 0.6015 / 0.807 | 0.6165 / 0.7850 / 0.9145 |
| chunks_c510_inb | in-batch negatives only (no BM25 negatives) | **0.4370 / 0.6370 / 0.835** | 0.5755 / 0.7400 / 0.896 |

Dense R@10 by length (<=384 / 384-700 / >700): c510 0.430 / 0.427 / 0.409, shuf 0.437 / 0.438 / 0.417, inb 0.442 / 0.458 / 0.386.
- Shuffling: no change (kept off).
- In-batch only gives the best dense retriever of the day (R@100 0.835) but the worst hybrid (R@30 -4.5, R@100 -2.0): without BM25 negatives the dense model learns what BM25 already finds, so fusing adds little. BM25 hard negatives make the dense side complementary to BM25. Kept: 3 BM25 negatives.


## Review memory at the candidate stage: upper bound (2026-12-11, CPU, `src/probes/memory_outside_probe.py`)

Question: should train reviews also add candidates (hybrid top-100 ∪ memory top-k), since now they only rescore the top-100?
Review-to-review BM25 (query reviews vs the 5 reviews of each of the 18k train-split items); a "clear match" has a best-vs-2nd margin above a quantile of the val margins (val gold is never a train-split item, so val is the null).

| margin above null quantile | val: clear / outside top-100 | test: clear / outside top-100 / already in top-10 | test excess outside (test - null) |
|---|---|---|---|
| 0.90 | 0.100 / 0.0065 | 0.174 / 0.0109 / 0.1101 | ~87 queries (0.44%) |
| 0.99 | 0.010 / 0.0005 | 0.036 / 0.0010 / 0.0294 | ~9 queries (0.05%) |
| 0.999 | 0.001 / 0.0000 | 0.011 / 0.0002 / 0.0096 | ~4 queries (0.02%) |

- Most clear test matches are already in the hybrid top-10 (0.110 of 0.174 at the loosest threshold). The matches outside the top-100 exceed the null by about 87 queries, so even if every one were a real answer and ended in the top-10, R@10 could rise by at most ~0.4 points.
- Decision: no memory candidates at the retrieval stage. (A dense review-to-review match could find other queries; not measured.)

## Hubness reduction over the test pool (2026-12-11, CPU, `src/probes/hub_submit.py`)

Base = the Kaggle-0.73270 pipeline: z(ce) + 2 z(hyb) + 1.0 z(review-augmented BM25) over the st_final top-100 (`hub_base.csv` reproduces 0.73270 exactly).
Inverted softmax: s' = s/tau - lam * log(sum over the test queries that list the item of exp(s/tau)); an item that many test queries rank high is pushed down. No label is used; train gold items are all distinct, so if test was built the same way an item answers at most one test query (assumption).

In the base, **44.5% of test queries share their rank-1 item with another test query** (25.3% before the review term was added; val 3.1%).

| tau | lam | val R@10 (val+test pool, no review term) | test rank-1 shared | rank-1 changed vs base | top-10 overlap with base | Kaggle |
|---|---|---|---|---|---|---|
| - | 0 (base) | 0.7000 | 0.445 | - | 10/10 | 0.73270 |
| 2 | 0.25 | 0.7085 | 0.357 | 0.104 | 8.94 | 0.74801 |
| 1 | 0.5 | 0.6895 | 0.249 | 0.202 | 7.72 | 0.75375 |
| **2** | **0.5** | 0.7010 | 0.263 | 0.201 | 8.04 | **0.75556** |
| 4 | 0.5 | 0.7165 | 0.300 | 0.208 | 8.14 | 0.75385 |
| 2 | 0.75 | 0.7000 | 0.172 | 0.300 | 7.14 | 0.75405 |
| 2 | 1.0 | 0.6900 | 0.098 | 0.433 | 6.23 | 0.74156 |
| 4 | 1.0 | 0.7115 | 0.198 | 0.443 | 6.15 | 0.74116 |

- +2.3 points on Kaggle at tau 2, lam 0.5; flat between lam 0.5 and 0.75, worse at 1.0. Val cannot show it: val has 2,000 queries, so few val items collide, and the pool mixes val with test lists.
- Earlier (12-10, `dual_softmax_probe.py`) the same idea was dropped after +0.85 on val; the gain is a test-pool effect (19,858 queries over 50k items).
- 8 Kaggle submissions were used to pick tau/lam; the public board is part of the test set, so the choice may overfit it a little. Stop tuning here.


## Final pipeline run (`run_final.sh`, AWS ku-bda-04, started 2026-12-12 00:17 KST)

Candidates `hybrid_c510` (top-100). CE: bert-base, chunks <= 320, hn3f, review shuffle, 3 fixed epochs, full train (18,000).

| model | val R@10 (depth 30, w=1) ep 1 / 2 / 3 | chosen depth, w | val R@10 | Kaggle |
|---|---|---|---|---|
| teacher = **clean** (no pseudo labels, no hubness) | 0.7170 / 0.7150 / 0.7160 | 100, 1.0 | 0.7260 | 0.75727 (2026-12-12) |
| teacher + hubness tau 2, lam 0.5 (`--tag teacher_hub`, no pseudo labels) | same model | 100, 1.0 | - | **0.77721** (2026-12-12) |
| teacher + hubness tau 4, lam 0.5 | same model | 100, 1.0 | - | 0.77298 (2026-12-12) |
| old pipeline st_final, no hubness (12-10) | - | 100 | 0.7000 | 0.73270 |
| old pipeline + hubness tau 2, lam 0.5 | - | 100 | 0.7010 | 0.75556 |

- Hubness on the clean teacher: +2.0 (tau 2) / +1.6 (tau 4) on Kaggle; vs the clean file, rank-1 changed for 19.3% / 23.7% of test queries, top-10 overlap 8.06 / 7.73. tau 2 again beats tau 4, as with the old pipeline (0.75556 vs 0.75385).
- Depth matters now: best val per depth 0.7160 (30) / 0.7195 (50) / 0.7260 (100). The old concat CE was flat (0.6950 / 0.6980 / 0.7000).
- The clean version beats the old pipeline with pseudo labels and hubness, using neither. +2.46 Kaggle over the old no-hub base, in line with +2.6 on val.
- Val 0.7260 is the best of 21 (depth, w) settings, so it may be 0.3-0.5 optimistic.
- Teacher took 8 h 25 min: training ~3 h 20 min, val + test scoring at depth 100 ~5 h.
- Pseudo labels from the teacher: margin 2.25, val precision 90.1%, 340 val + 3,481 test labels (~345 test labels expected wrong).
- Final CE (train + pseudo, 5,456 steps/epoch): ep 1 val 0.7110 at depth 30, w=1 (teacher 0.7170). Its val is not a clean comparison: 340 val queries are in its training data via pseudo labels.

## TTA on a cross-encoder trained with review shuffling (2026-12-12, laptop RTX 4060, `src/probes/tta_shuf_local.sh`)

Small copy of the final CE recipe (hybrid_c510, chunks <= 320, hn3f, `--train_shuffle`), first 4,000 train queries, 2 epochs (training + 6 val passes: 12:18-14:09). Val 2,000 queries, depth 30; pass 0 = original review order.

| | CE alone R@10 | CE + hybrid R@10 (w=1) |
|---|---|---|
| single order, pass 0 | 0.6670 | 0.7015 |
| single orders 0-5 (range) | 0.6560-0.6670 | 0.6965-0.7020 (mean 0.7001) |
| average of 2 orders | 0.6640 | 0.7055 |
| average of 3 orders | 0.6645 | 0.7050 |
| average of 4 orders | 0.6685 | 0.7065 |
| average of 5 orders | 0.6670 | 0.7075 |
| average of 6 orders | 0.6675 | 0.7055 |

- Training with shuffling did not make the CE order-invariant: the CE top-1 still changes for 27-29% of queries between two orders (29.8% for the fixed-order model of 12-11).
- Unlike the fixed-order model (pilot_b: +0.05 fused), averaging orders now helps the fused score: +0.4 over pass 0 and +0.5 over the mean single order, already at 2 orders, flat after that. Small: about half of one val standard error (~1.0 point), though a paired comparison is less noisy.

Depth 100 (same model, 3 orders, 14:09-16:05):

| | CE alone R@10 | CE + hybrid R@10 (best w) |
|---|---|---|
| single orders 0 / 1 / 2 | 0.6125 / 0.6125 / 0.6115 | 0.7090 / 0.7075 / 0.7060 (w=2) |
| average of 2 orders | 0.6265 | 0.7110 (w=1) |
| average of 3 orders | 0.6235 | 0.7080 (w=2) |

- At depth 100 the gain shrinks to +0.05 to +0.35 and does not grow with more orders; the CE top-1 changes for 30-32% of queries between orders. Each extra order is one more full test pass at depth 100 (~4 h on the L4). Used anyway for the final submission with 2 orders (`run_tta.sh`, user decision: an ensemble over orders may be steadier on the private board). See F34.

## Ensembles of cross-encoders (2026-12-12, CPU, existing val score files, no new training)

Question: does averaging several cross-encoders help, and which kind? Scores are z-scored per query, the CE scores averaged, then `+ w z(hybrid)` (w from 0.5 / 1 / 2). "vs single" is a paired bootstrap over the 2,000 val queries (95% interval).

Pilot scale (hybrid_bert top-30; the chunk CE is `pilot_b`, 4,000 train queries):

| CE scores averaged | CE alone | CE + hybrid | vs the single chunk CE |
|---|---|---|---|
| chunk CE (`pilot_b`) | 0.6605 | 0.6945 | - |
| + 2 copies of the recipe (`pilot_shuf`, `pilot_clean`) | 0.6645 | 0.7020 | +0.75 [-0.05, +1.60] |
| + DeBERTa chunk CE (`pilot_deb`) | 0.6775 | 0.7015 | +0.70 [-0.15, +1.55] |
| + concat-512 CE, full train (`st_r0_ce` = `rerank_bert`) | 0.6845 | 0.7070 | +1.25 [+0.20, +2.30] |
| 2-epoch chunk CE + concat CE + DeBERTa | 0.6955 | 0.7100 | +1.30 [+0.35, +2.20] |

The CE-alone top-1 differs for 61% of queries between the chunk CE and the concat CE, 39-41% between copies of one recipe. Averaging the old teacher and the CE retrained on its pseudo labels gave nothing (0.6940 vs 0.6950).

Full-size teacher (`final_teacher`, hybrid_c510) + old concat CEs scored on the old candidates (hybrid_bert; an item missing from the old list gets the old row minimum; old weight 0.5):

| depth | teacher + hybrid | + `rerank_bert` (train only, old top-30) | + `st_final` (pseudo labels, old top-100) |
|---|---|---|---|
| 30 | 0.7160 | 0.7155 (-0.05) | 0.7215 (+0.55 [-0.20, +1.30]) |
| 50 | 0.7195 | 0.7235 (+0.40 [-0.40, +1.20]) | 0.7300 (+1.05 [+0.40, +1.75]) |
| 100 | 0.7260 | 0.7265 (+0.05 [-0.85, +0.90]) | 0.7320 (+0.60 [-0.30, +1.45]) |

- Old lists cover 78% / 98% of the new top-30 (`rerank_bert` / `st_final`) and 30% / 81% of the new top-100.
- The gain seen at pilot scale mostly disappears next to the stronger teacher: nothing for the train-only concat CE, +0.5 to +1.0 for `st_final`, inside the noise at depth 100. Not adopted for the clean version; for the final version only a Kaggle submission could settle it.

## Late interaction (ColBERT-style) reranker, pilot (2026-12-12, laptop RTX 4060, `src/colbert.py`, `src/probes/colbert_local.sh`)

bert-base-uncased, token vectors of 128 dims, score = weighted mean over review tokens of the best-matching item token (learned token weights, learned temperature). Same budget as the CE pilots: first 4,000 train queries, 3 epochs, batch 16 queries x (1 gold + 7 hybrid negatives, 3 from ranks 1-10, near-duplicate titles skipped) with the other items in the batch as extra negatives, candidates hybrid_c510, item text 256 tokens. 31 / 28 min of training, val scoring (2,000 x 100 pairs incl. encoding 45k items) 2.5 min.

| arm | query side | late alone R@10, depth 30 / 100 | late + hybrid (best w) | CE pilot + hybrid + late (depth 30) | teacher + hybrid + late (depth 100) |
|---|---|---|---|---|---|
| (hybrid only) | | | 0.6640 | | |
| (CE pilot `ep2_c510_hn3f2` / teacher, no late score) | | 0.6660 / 0.6640 | | 0.7025 | 0.7260 |
| `cb_reviews` | every review alone, <= 256 tokens | 0.5425 / 0.4590 | 0.6705 (w=2) | 0.7025 (+0.00 [-0.60, +0.60]) | 0.7295 (+0.35 [-0.35, +1.10]) |
| `cb_chunks` | reviews packed into chunks <= 510 | 0.5695 / 0.4875 | 0.6705 (w=4) | 0.7065 (+0.40 [-0.20, +1.00]) | 0.7280 (+0.20 [-0.70, +1.15]) |

- Val per epoch (depth 30, late alone): reviews 0.5365 / 0.5420 / 0.5425, chunks 0.5490 / 0.5620 / 0.5695. Train loss 4.3 -> 1.4 (chance over 128 items: 4.85).
- The late score is 10-12 points below a cross-encoder trained on the same 4,000 queries and adds only +0.65 to the hybrid. It disagrees with the CE on the top-1 of ~80% of queries, but it is too weak for that to help: no gain over CE + hybrid at any weight (pre-set bar: +1 point).
- Chunks beat single reviews by 2.7 points, the same direction as for the bi-encoder (F24-F26).
- Decision: no full run on AWS. See F36.
