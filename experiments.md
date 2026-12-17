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
- `bert-large-uncased`: **allowed, pilot only** (2026-12-12). Model card (huggingface.co/google-bert/bert-large-uncased): BookCorpus + English Wikipedia, MLM + NSP, 24 layers / 1024 hidden / 336M parameters; no downstream fine-tuning, no Amazon or MS MARCO data mentioned. Same basis as bert-base. Not in the final method (cost, see the pilot section).
- `intfloat/e5-base-v2`: **NOT ALLOWED** (TA ruling 2026-11-13, post "Eligibility of Model: e5-base-v2"): its training data is not publicly documented. All e5 runs were dropped.
- Checkpoints trained for retrieval / QA on MS MARCO (e.g. `intfloat/e5-base` v1, `cross-encoder/ms-marco-*`, `sentence-transformers/msmarco-*`): **not used** until the TA confirms them. Some MS MARCO web passages come from amazon.com pages (full-text search of MS MARCO v1.1 train on the HF dataset viewer: 606 of 82,326 queries have rows matching "amazon.com"), which may fall under "Amazon data as part of a mixture". Re-checked 2026-12-14 16:36 through the same search API: the search matches by token, so 606 is not an exact count (6 of the first 10 matches had no amazon.com URL). What is confirmed by reading returned rows: passages whose URL is an amazon.com product page (`/dp/`; 18 distinct product URLs in 15 queries of one result page, 2 of them marked `is_selected` = 1, i.e. positive training passages), plus amazon.com help and forum pages. No `/product-reviews/` URL was seen in the rows read (about 40). TA answer 2026-12-14 (given in person, relayed by the user, not yet in writing): the MS MARCO dataset is allowed; no MS MARCO checkpoint is used in any result so far. Since 2026-12-14 20:08 two MS MARCO rerankers were tried in a pilot only (section "MS MARCO reranker checkpoints as the cross-encoder start"); no submission uses them. `intfloat/e5-base` (v1) was tried in a bi-encoder pilot on 2026-12-14 22:17 (section "Bi-encoder started from `intfloat/e5-base` (v1)"); no submission uses it.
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
| teacher + hubness tau 2, lam 0.5 (`--tag teacher_hub`, no pseudo labels) | same model | 100, 1.0 | - | 0.77721 (2026-12-12) |
| teacher + hubness tau 4, lam 0.5 | same model | 100, 1.0 | - | 0.77298 (2026-12-12) |
| final CE (train + pseudo labels), no hubness | 0.7110 / 0.7150 / - | 100, 1.0 | 0.7345 | 0.75969 (2026-12-12) |
| final CE + hubness tau 2, lam 0.5 | same model | 100, 1.0 | 0.7450 | **0.78205** (2026-12-12) |
| final CE + hubness tau 4, lam 0.5 (`_final.csv`) | same model | 100, 1.0 | 0.7420 | - |
| old pipeline st_final, no hubness (12-10) | - | 100 | 0.7000 | 0.73270 |
| old pipeline + hubness tau 2, lam 0.5 | - | 100 | 0.7010 | 0.75556 |

- Hubness on the clean teacher: +2.0 (tau 2) / +1.6 (tau 4) on Kaggle; vs the clean file, rank-1 changed for 19.3% / 23.7% of test queries, top-10 overlap 8.06 / 7.73. tau 2 again beats tau 4, as with the old pipeline (0.75556 vs 0.75385).
- Depth matters now: best val per depth 0.7160 (30) / 0.7195 (50) / 0.7260 (100). The old concat CE was flat (0.6950 / 0.6980 / 0.7000).
- The clean version beats the old pipeline with pseudo labels and hubness, using neither. +2.46 Kaggle over the old no-hub base, in line with +2.6 on val.
- Val 0.7260 is the best of 21 (depth, w) settings, so it may be 0.3-0.5 optimistic.
- Teacher took 8 h 25 min: training ~3 h 20 min, val + test scoring at depth 100 ~5 h.
- Pseudo labels from the teacher: margin 2.25, val precision 90.1%, 340 val + 3,481 test labels (~345 test labels expected wrong).
- Pseudo labels (final CE vs teacher): +0.24 on Kaggle without hubness (0.75969 vs 0.75727), +0.48 with tau 2 (0.78205 vs 0.77721); val +0.85. The 340 pseudo-labelled val queries do not explain the val gain: on the other 1,660 val queries R@10 is 0.6861 vs 0.6783 (+0.78); on the 340, 0.9706 vs 0.9588. The two models agree on the test rank-1 for 79% of queries (top-10 overlap 8.4).
- Final run ended 12-12 08:53 UTC (final CE 23:44-08:52: training ~4 h, val + test scoring at depth 100 ~5 h). The auto-download failed (laptop asleep); zips taken from SageMaker/ by hand. The ckpt zip has final_teacher, final_ce, hybrid_c510 candidates and pseudo labels, not ft_bert_c510 (it is on the old account).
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

## Two-case ranking with the review memory, prototype (2026-12-12 evening, CPU ~2 min, `src/probes/two_case_probe.py`, `src/probes/memory_gate_probe.py`)

Trigger: the public board shows a cluster at 0.85-0.87 and a top score of 0.907 while we are at 0.78. Question: what structure of the task are we not using?
Scores: teacher cross-encoder (`final_teacher`, no pseudo labels), depth 100, meta = z(CE) + 1.0 z(hybrid). No test labels are used; nothing here was submitted yet.
"Memory" = the train items, whose 5 train reviews we hold. Val gold is never a train-split item, so val shows the behaviour of a query whose answer is not in the memory.

1. Label-free counts (test vs val as the no-memory reference):

| | val (18k memory) | test (18k memory) | test (20k memory) |
|---|---|---|---|
| rank-1 of meta is a train item | 0.316 | 0.421 | 0.460 |
| train items among the 100 candidates | 0.443 | 0.345 | 0.382 |
| best review-to-review BM25 match == meta rank-1 | 0.031 | 0.127 | 0.135 |
| best review match in meta top-10 | 0.2525 | 0.3835 | 0.394 |
| best review match among the candidates | 0.704 | 0.7915 | 0.796 |

- Estimate (not verified): 38-45% of the test answers are train items. Catalog share of train items: 0.40.
- Test candidate lists hold fewer train items than val lists (0.345 vs 0.443), so val is not an exact stand-in for the non-memory test queries.

2. What a non-memory query gets under each rule (val R@10, verified):

| rule | val R@10 |
|---|---|
| no review term | 0.7260 (R@1 0.3960) |
| current rule in `final_fuse.py`: one list, + 1.0 z(review-augmented BM25) | 0.6705 |
| one list, + 0.25 / 0.5 x review-to-review z-score | 0.6360 / 0.5360 |
| train-split items removed from the candidates (perfect routing) | **0.8010** (R@1 0.4855) |

- The current rule costs a non-memory query 5.55 points, and it puts 5.23 train items into the average test top-10 (rank-1 is a train item for 59.5% of the test queries).
- Kaggle 0.75727 (teacher, current rule, no hubness) with 0.6705 on the non-memory side implies about 0.86-0.90 on the memory side for a memory share of 0.38-0.45 (estimate; assumes non-memory test queries behave like val). This is a reading of a public score only: it is not an input to any rule (p below is the catalog share, fixed beforehand) and is not for the report.
- Removing the train items lifts a non-memory query by 7.5 points: train items are over-represented among the strong distractors.

3. Two-case rule: train candidates are ranked by meta + w x review-to-review z, non-train candidates by meta alone; each side is turned into probabilities (softmax, temperature 1.1 fitted on val) and the lists are merged by p x P(train side) vs (1 - p) x P(non-train side). p is a prior, not a fitted value.

| rule | val R@10 (non-memory side) | train items in the test top-10 | test rank-1 is a train item |
|---|---|---|---|
| p=0.3, w = 0.25 / 0.5 / 1.0 | 0.7550 / 0.7545 / 0.7595 | 3.49 / 3.36 / 3.06 | 0.275 / 0.321 / 0.390 |
| p=0.4, w = 0.25 / 0.5 / 1.0 | 0.7370 / 0.7405 / 0.7480 | 4.10 / 3.89 / 3.49 | 0.471 / 0.515 / 0.582 |
| p=0.5, w = 0.25 / 0.5 / 1.0 | 0.7170 / 0.7220 / 0.7325 | 4.66 / 4.39 / 3.90 | 0.660 / 0.700 / 0.762 |
| fixed split: 3 train + 7 non-train (w=0.5) | 0.7630 | 3 | - |
| fixed split: 5 train + 5 non-train (w=0.5) | 0.7195 | 5 | - |

- Against the current rule (0.6705) the non-memory side gains 7.8 points at p=0.4, w=1.0 and 9.3 points with the 3 + 7 split.
- The memory side cannot be measured locally. Break-even: with a memory share of 0.4, the two-case rule (p=0.4, w=1.0) beats the current rule unless memory-side R@10 falls by more than ~11.6 points (3 + 7 split: ~13.9 points). Train items get 3.5 of the 10 places instead of 5.2.
- Trial CSVs (7 files, 19,858 rows each) were written outside the repo; the script reproduces them byte for byte. Not submitted yet (waiting for the user's go-ahead).
- Same probe on the final CE (train + pseudo labels; scores in `outputs/aws_results/results_1212_0853/outputs`, val not clean for this model): no review term 0.7345, current rule 0.6755, train-split items removed 0.8040, t = 1.2; two-case p=0.3 / 0.4 / 0.5 at w=0.5: 0.7595 / 0.7445 / 0.7240, p=0.4 w=1.0: 0.7460, 3 + 7 split 0.7690. Same picture as the teacher. Kaggle reference for these files: final CE, current rule, no hubness 0.75969.
- Output files are named `2021190616_tc_p<p>_w<w>.csv` and `2021190616_tc_split<k>.csv` (tc = two-case).

Kaggle (2026-12-12 21:28 KST, final CE scores, no hubness; reference = final CE with the current rule, no hubness, 0.75969):

| file | val R@10 (non-memory side) | train items in the test top-10 | Kaggle | vs 0.75969 |
|---|---|---|---|---|
| `tc_p0.3_w0.5` | 0.7595 | 3.39 | 0.76281 | +0.31 |
| `tc_p0.4_w0.5` | 0.7445 | 3.97 | 0.77077 | +1.11 |
| `tc_p0.5_w0.5` | 0.7240 | 4.51 | **0.77359** | +1.39 |
| `tc_p0.4_w1.0` | 0.7460 | 3.60 | 0.76553 | +0.58 |
| `tc_split3` (3 train + 7 non-train) | 0.7690 | 3 | 0.76090 | +0.12 |

- The rule helps, but by 1.1-1.4 points, not the 3-5 hoped for. The order on Kaggle is the reverse of the order on val: the more places the non-train side gets, the less is gained.
- Reading: what the non-memory side gains, the memory side loses almost in full when train items get fewer places. The review-to-review BM25 does not put the right train item into the first 3-4 train places often enough. The best variant keeps 4.5 train items (current rule: 5.2).
- w=0.5 beats w=1.0 at p=0.4 (+0.5): the review-to-review score should not dominate the model score on the train side.
- Public board = about half of the test queries, so one score has a standard error of ~0.4 points; 0.77077 vs 0.77359 is not a reliable difference.
- With hubness on top (2026-12-12 21:34 KST): `tc_p0.5_w0.5_t2` = two-case p=0.5, w=0.5, then inverted softmax tau 2, lam 0.5 on the merged score (val 0.7355 vs 0.7240 without): Kaggle **0.78547**, against 0.78205 for the current rule with the same hubness step (+0.34, inside one standard error of the public score). Hubness adds +1.19 here (+2.24 on the current rule): the two steps overlap, both push down train items that many queries rank high.
- Teacher (no pseudo labels), two-case p=0.5, w=0.5, t=1.1 (2026-12-12 21:55 KST): no hubness **0.76815** (current rule 0.75727, +1.09), with hubness tau 2, lam 0.5 **0.78185** (current rule 0.77721, +0.46). Val (non-memory side) 0.7220 / 0.7375. Pseudo labels add +0.36 to +0.54 under the two-case rule (0.77359 vs 0.76815, 0.78547 vs 0.78185).
- Separate temperature for the train side (final CE, p=0.5, w=0.5, non-train side t=1.2). With one temperature the rank-1 item is a train item for 69.9% of the test queries (model without review term: 45.9%). Raising the train-side temperature t_A lowers that share and spreads train items over the top-10:

| t_A | val R@10 (non-memory side) | train items in the test top-10 | test rank-1 is a train item | Kaggle |
|---|---|---|---|---|
| 1.2 (same as the other side) | 0.7240 | 4.51 | 0.699 | 0.77359 |
| 2.0 | 0.7110 | 5.39 | 0.489 | 0.77379 |
| 1.2 + hubness tau 2 | 0.7355 | 4.24 | 0.618 | 0.78547 |
| 1.6 + hubness tau 2 | 0.7165 | 4.47 | 0.451 | 0.78618 |
| 2.0 + hubness tau 2 | 0.7100 | 4.56 | 0.320 | **0.78628** |

- No effect: +0.02 to +0.08, far inside the noise, although the share of train items at rank 1 moves from 0.70 to 0.32. Recall@10 does not react to the order inside the top-10, and the number of train items in the top-10 barely changes once hubness is applied (4.2-4.6). Kept at one temperature (simpler). See F38.
- Teacher, settings around p=0.5, w=0.5 (all with hubness tau 2, lam 0.5; Kaggle 2026-12-12 22:01 KST):

| p | w | train-side temperature | val R@10 (non-memory side) | train items in the test top-10 | Kaggle |
|---|---|---|---|---|---|
| 0.4 | 0.5 | 1.1 | 0.7640 | 3.90 | 0.77963 |
| 0.5 | 0.5 | 1.1 | 0.7375 | 4.17 | 0.78185 |
| 0.6 | 0.5 | 1.1 | 0.7125 | 4.44 | **0.78356** |
| 0.5 | 0.25 | 1.1 | 0.7285 | 4.30 | 0.77550 |
| 0.5 | 1.0 | 1.1 | 0.7635 | 3.87 | 0.77993 |
| 0.5 | 0.5 | 2.0 | 0.7035 | 4.53 | 0.78114 |

- A flat plateau: every setting but w=0.25 lies within 0.4 points (one standard error of the public score). p=0.6 is nominally best (+0.17 over p=0.5). The settings are not the lever; left at p=0.5, w=0.5, one temperature.
- Next: a dense review-to-review score on the train side (`src/probes/review_dense_probe.py`, old bi-encoder `ft_bert_listwise_neg3_ep8` from `ckpt_1211_0258.zip`).
- Open: a stronger review-to-review matcher (dense), hubness reduction on top.

## bert-large-uncased cross-encoder, pilot (2026-12-12 18:54-22:09, laptop RTX 4060, `src/probes/large_local.sh`)

Same recipe and budget as the bert-base pilot `tta_shuf` (pass 0): candidates hybrid_c510, review chunks <= 320, hn3f, review shuffle, first 4,000 train queries, 2 epochs, val top-30. Only the model name changes. Gradient checkpointing (8 GB GPU), 4.8 s/step, ~80 min per epoch, val scoring 34 min (bert-base on the same laptop: 1.2 s/step, 20 min per epoch, no gradient checkpointing), peak 78 C.

| model | params | CE alone R@10 | CE + hybrid R@10 (w=1) | R@1 (w=1) |
|---|---|---|---|---|
| bert-base-uncased (`tta_shuf`, pass 0) | 110M | 0.6670 | 0.7015 | 0.3640 |
| bert-large-uncased (`large_hn3f_shuf2`) | 336M | 0.6890 | 0.7105 | 0.3705 |
| difference, paired bootstrap 95% | | +2.20 [+0.80, +3.60] | +0.90 [-0.20, +1.95] | +0.65 [-0.70, +1.90] |
| base + large + hybrid (ensemble) | | | 0.7115 (+1.00 [+0.10, +1.90] over base + hybrid) | |

- The larger model is clearly better alone (+2.2) but less than half of that survives the fusion with the hybrid score (+0.9, interval includes 0): the same pattern as every other reranker change (F22, F32, F35).
- Train loss at the end of epoch 1 / 2: 1.56 / 1.23 (bert-base: 1.66 / 1.34). bert-large learns from 4,000 queries without the slow start DeBERTa had (F23).
- Cost of a full run on the L4 (estimate: 3-4x the bert-base time; the laptop step is 4x slower, part of it from gradient checkpointing): ~11 h training + ~17 h scoring at depth 100 (5 h at depth 30) against ~12 h of budget left. Not run. See F39 / D20.
- Hybrid weight does not change the picture (user question, 2026-12-12 22:12; same val candidates, paired bootstrap). R@10 of base / large at hybrid weight 0 / 0.1 / 0.25 / 0.5 / 0.75 / 1.0 / 1.5 / 2.0: 0.6670 / 0.6760 / 0.6890 / 0.7005 / 0.7030 / 0.7015 / 0.7045 / 0.6975 against 0.6890 / 0.7010 / 0.7055 / 0.7100 / 0.7110 / 0.7105 / 0.7075 / 0.7030. Best vs best: 0.7045 vs 0.7110 (+0.65). The gap is large only where both are low (weight <= 0.25: +1.65 to +2.50).
- BM25 and dense weighted separately (z(CE) + a z(BM25) + b z(dense), a, b in 0-1): best base 0.7020 at (0.5, 0.5), best large 0.7095 at (0.3, 0.3), +0.75 [-0.40, +1.90]. Dense alone never passes 0.6845 / 0.6965, BM25 alone 0.6750 / 0.6975: both parts are needed, for either model.

## Dense review-to-review score on the train side (2026-12-12 22:09-22:13, laptop RTX 4060, `src/probes/review_dense_probe.py`)

Bi-encoder `ft_bert_listwise_neg3_ep8` (old retriever, reviews concatenated to <= 384 tokens, trained on review -> item pairs; the only bi-encoder checkpoint on the laptop). Each review set (2,000 val + 19,858 test + 20,000 train) -> one vector, 166 s. Cosine between a query's review set and every train review set, z-scored per query; used like the BM25 review-to-review z-score. Teacher scores, p=0.5, t=1.1.

Label-free quality of the matcher (18k memory on both sides; val = chance level, test - val = real matches):

| matcher | best match == meta rank-1: val / test (gap) | best match in meta top-10: val / test (gap) |
|---|---|---|
| BM25 (k1=3, b=1, log query) | 0.0310 / 0.1270 (+0.096) | 0.2525 / 0.3835 (+0.131) |
| dense (bi-encoder) | 0.0410 / 0.1223 (+0.081) | 0.3100 / 0.4048 (+0.095) |

- BM25 and dense pick the same best match for 12.2% of the val and 19.7% of the test queries.
- The dense matcher is not sharper than BM25: smaller gaps and a higher chance level (it puts look-alike products of the same kind on top, also when the answer is not a train item).

Two-case rule with each train-side score (val R@10 = non-memory side; no / with hubness tau 2, lam 0.5):

| train-side review score | val R@10 | train items in the test top-10 | Kaggle (with hubness) |
|---|---|---|---|
| 0.5 x BM25 (reference) | 0.7220 / 0.7375 | 4.39 / 4.17 | 0.78185 |
| 0.25 / 0.5 / 1.0 x dense | 0.7140 / 0.7150 / 0.7195 (0.7250 / 0.7260 / 0.7345) | 4.83 / 4.75 / 4.57 | 1.0 x dense: 0.77449 (-0.74) |
| 0.5 x BM25 + 0.25 / 0.5 x dense | 0.7245 / 0.7265 (0.7425 / 0.7450) | 4.32 / 4.24 | 0.5 + 0.5: 0.78446 (+0.26) |
| 0.25 x BM25 + 0.5 x dense | 0.7195 (0.7370) | 4.49 | not submitted |

- Kaggle (2026-12-12 22:16 KST): dense alone is worse than BM25 alone (-0.74), as the label-free gaps said; BM25 + dense is +0.26, inside the noise. The retrieval bi-encoder is not a useful review-to-review matcher. See F40.
- Same on the final CE (train + pseudo labels; 2026-12-12 22:21 KST, hubness tau 2): 0.5 x BM25 + 0.5 x dense **0.78970**, against 0.78547 with BM25 alone (+0.42). Val (non-memory side) 0.7380 vs 0.7355. Label-free gaps on this model: BM25 +0.106, dense +0.084.
- BM25 + dense is nominally better on both cross-encoders (+0.26 teacher, +0.42 final CE), each time about one standard error of the public score. Best so far: 0.78970.
- Limitation of this dense score (user remark): the old bi-encoder reads the concatenated reviews up to 384 tokens only, and the median review set is 370 tokens, so close to half of the sets are compared without their last reviews, on both sides. BM25 reads everything. Part of the BM25 vs dense gap may be truncation, not the model.

### Review sets as chunks, nothing cut (2026-12-12 22:30-22:51, user request; `review_dense_probe.py --units chunks --c_budget 382`)

Same bi-encoder, no training. Whole reviews are packed into chunks of <= 382 tokens (1.8 chunks per set on average; 35k-36k chunks for 20k sets, 313 s on the laptop GPU, vectors kept in `outputs/ab/emb_reviews_chunks382.npz`). Set-to-set score from the chunk-pair cosines:
- `mm`: for each chunk the best-matching chunk of the other set, averaged over the chunks, both directions averaged (MaxSim on chunks);
- `lse`: the same with a soft maximum, tau * log(mean(exp(cos / tau)));
- `mv`: cosine of the mean chunk vectors, i.e. the average over all chunk pairs.

| review-to-review matcher | best match == meta rank-1: test - val | best match in meta top-10: test - val | Kaggle teacher (BM25 0.5 + dense 0.5, hubness) | Kaggle final CE |
|---|---|---|---|---|
| BM25 alone | +0.096 | +0.131 | 0.78185 | 0.78547 |
| dense, concat <= 384 (cut) | +0.081 | +0.095 | 0.78446 | **0.78970** |
| dense, chunks `mm` | +0.089 | +0.111 | not submitted | not submitted |
| dense, chunks `lse` tau 0.05 (0.02) | +0.089 (+0.087) | +0.116 (+0.108) | **0.78628** | 0.78930 |
| dense, chunks `mv` | +0.097 | +0.106 | 0.78587 | 0.78930 |

- Removing the truncation improves the label-free gaps of the dense matcher (rank-1 +0.081 -> +0.089 to +0.097), to about the level of BM25. On Kaggle the chunked and the cut version are the same within noise (teacher +0.14 / +0.18, final CE -0.04).
- The way the chunk pairs are aggregated (best pair, soft maximum, all pairs) makes no measurable difference: gaps within 0.01, Kaggle within 0.04.
- BM25 + dense beat BM25 alone in all six submissions (+0.26 to +0.44). The submissions are not independent (same public queries, nearly the same lists), but the direction is stable: about +0.4.

## Review timestamps as a matching signal (2026-12-12 23:25, CPU ~2 min, `src/probes/time_llr_probe.py`)

Trigger: the text matchers of the train side all stop at the same level (F40). The reviews also carry `timestamp`, `rating`, `helpful_vote`, `verified_purchase`; none of these had been used.

- Review years: 2000-2023, median 2020. Item medians vary with a std of 3.1 years; inside one 5-review set the std is 0.62 years (median), the range 1.7 years. An item's reviews sit in a narrow time window.
- Labelled stand-in (train split, reviews split 2 + 3, against another item of the same category): |median difference| 0.46 y for the same item vs 2.36 y; closest pair of reviews 0.10 vs 1.15 y. AUC 0.82-0.83 for a single time feature, 0.555 for the mean rating.
- The stand-in transfers to the real 5-vs-5 setting, unlike the text simulation (F8): for test pairs where the model's rank-1 and the best BM25 review match agree (13.5% of the test queries, mostly real matches), the two time ranges overlap for 90.5% and the median difference is 0.54 y; for the same kind of pair on val (3.1%, all false) 51.6% and 1.85 y; for the best-ranked train candidate of the other test queries 60.3% and 1.55 y.
- Score: time density of item X from its 5 train review times, f_X(t) = 0.9 mean_j Laplace(t - x_j; 0.35 y) + 0.1 g(t), g = density of all train review times; LLR(Q, X) = sum over the query's reviews of log f_X(q_i) - log g(q_i). Bandwidth and background share fitted by leave-one-out on the train split. AUC 0.855 on the 2 + 3 stand-in (same item mean +1.7, other item -2.1).
- A time-compatible train candidate exists by chance for most queries (best LLR > 3 among the train candidates: val 84.0%, test 84.5%), so the time score cannot stand alone: it re-ranks the train side together with the text score.

Val R@10 (non-memory side; teacher / final CE; lam = weight of the LLR in the logit):

| rule | no hubness | hubness tau 2, lam 0.5 | train items in the test top-10 |
|---|---|---|---|
| two-case, BM25 0.5 (reference) | 0.7220 / 0.7240 | 0.7375 / 0.7355 | 4.2 |
| two-case, BM25 0.5 + time, lam 0.25 / 0.5 / 1.0 | 0.7315 / 0.7380 / 0.7505 (teacher) | 0.7520 / 0.7660 / **0.7860** (teacher), 0.7520 / 0.7640 / 0.7880 (final CE) | 3.9 / 3.7 / 3.4 |
| one list, model + time on train items, lam 0.25 / 0.5 / 1.0 | 0.7350 / 0.7070 / 0.6285 | 0.7515 / 0.6925 / 0.5435 | 3.6 / 3.9 / 4.4 |
| train-split items removed (upper bound) | 0.8010 / 0.8040 | | |

- With the time score the train side becomes sharply peaked, fewer train items enter the top-10 and the non-memory side comes close to its upper bound. Whether the memory side holds (the right train item must be the one the time score lifts) can only be seen on Kaggle.

Kaggle (2026-12-12 23:29 KST, all with hubness tau 2, lam 0.5):

| file | cross-encoder | rule | Kaggle | reference (same rule without the time score) |
|---|---|---|---|---|
| `tl_tch_tc_b0.5_l0.5_t2` | teacher | two-case, BM25 0.5 + time 0.5 | **0.82888** | 0.78185 (+4.70) |
| `tl_tch_tc_b0.5_l1.0_t2` | teacher | two-case, BM25 0.5 + time 1.0 | 0.82656 | 0.78185 (+4.47) |
| `tl_tch_one_l0.25_t2` | teacher | one list, model + time 0.25 on train items, no text review score | 0.82374 | 0.77721 (current rule) |
| `tl_fin_tc_b0.5_l1.0_t2` | final CE | two-case, BM25 0.5 + time 1.0 | 0.82818 | 0.78547 (+4.27) |

- The time score is worth +4.3 to +4.7 points, ten times the public standard error and more than everything else tried on 2026-12-12 together. The memory side gains, as the non-memory side did on val.
- Even without any text review score (one list, time only) the result is 0.82374: most of what the review memory can give comes from the timestamps, not from the review text.
- Time weight 0.5 vs 1.0: 0.82888 vs 0.82656, not a reliable difference. Pseudo labels no longer matter (teacher 0.82656 vs final CE 0.82818 at the same setting).

## Refining the review-memory evidence (2026-12-13 00:05, CPU; `src/two_case.py`, `src/final_fuse.py`)

The two-case rule now lives in `src/two_case.py` and is the default of `src/final_fuse.py` (`--rule two_case`; the old rule is `--rule aug`). `python src/final_fuse.py --scores final_teacher --tag <tag> --hub 2:0.5 --primary 2:0.5` reproduces the submitted 0.82888 file byte for byte (`cmp`).

Diagnostics (no test label anywhere; probes `src/probes/time_density_probe.py`, `memory_all_feats.py`, `memory_separability_probe.py`, `dense_time_judge_probe.py`):

| question | result |
|---|---|
| How much does one review field tell about the item? Leave-one-out log-likelihood of one review's value given the item's other 4 values, minus the same under the overall distribution (nats per review, train split) | timestamp 0.95 (single Laplace 0.35 y, the submitted model) -> **1.07** (mixture of fixed and item-adaptive bandwidths, EM weights); helpful_vote **0.41**; verified_purchase 0.12; review length 0.12; rating 0.03 |
| Can time alone find the item? 2 reviews as the query, the other 3 as the item, 18,000 train-split items | R@10 0.03, R@100 0.14, median rank about 1,100: time cuts the field about 15-fold, it does not retrieve |
| Can the review time be predicted from the catalog text (for items without reviews)? Ridge on TF-IDF, 5-fold out-of-fold | R2 0.46, residual std 2.30 y (marginal 3.28 y). Val, train-split items removed: 0.8010 -> 0.8110 with weight 1.0 |
| Can a query whose item has train reviews be recognised? Best per-query statistic, threshold at the 95th percentile of val (val holds no such query) | text only: 25-36% of them caught; text + time + helpful votes: 45-48%. Still far from a clean split (F37, F42) |
| Are val queries like the test queries without memory? Share of train items among the 100 candidates | val (train-split memory) 0.443, test 0.345 (same memory) / 0.382 (full memory); catalog share 0.36 / 0.40. Val queries sit among more train items than test queries, so val overstates the harm train candidates do to a non-memory query |
| Is the gold item among the 100 candidates at all? | val 0.9355: 6.5% of the queries cannot be answered from the list, whatever the reranking |

Candidate rules, teacher cross-encoder, each adding one part (val = the non-memory side only; hubness tau 2, lam 0.5; files `outputs/submissions/2021190616_m2{a-f}.csv`, written by `final_fuse.py`):

| tag | rule (`final_fuse.py` arguments) | val R@10 no hubness | val R@10 hubness | test rank-1 is a train item | Kaggle |
|---|---|---|---|---|---|
| (submitted) | defaults: BM25 0.5 + time 0.5 (single), p 0.5 | 0.7380 | 0.7660 | 0.795 | 0.82888 |
| m2a | `--time_model mix` | 0.7400 | 0.7710 | 0.796 | 0.83150 |
| m2b | + `--help_w 0.5` | 0.7500 | 0.7835 | 0.835 | 0.84046 |
| m2c | + `--cat_w 1.0` (time prior from the catalog text for the other side) | 0.7560 | 0.7940 | 0.824 | 0.84953 |
| m2d | + `--gate const` (p per query from the label-free gate) | 0.7930 | 0.8395 | 0.615 | 0.85356 |
| m2e | m2c + `--gate mass` (prior = the model's mass on train candidates) | 0.7845 | 0.8385 | 0.586 | **0.85627** |
| m2f | m2d + `--outside 5` (train items outside the 100 candidates) | 0.7935 | 0.8400 | 0.605 | 0.85557 |

- The gate: mean p_q is 0.226 on val (no memory query there), 0.367 on test against the same memory (catalog share 0.36) and 0.405 against the full memory (0.40). The estimated density ratio test / val bottoms at 0.61 where a mixture with 64% non-memory queries cannot go below 0.64: roughly consistent.
- Val can only show the non-memory side, and there every step that takes slots away from train candidates helps. Whether the memory side keeps its recall under the gate is only visible on Kaggle.
- Kaggle (2026-12-13 00:12 KST): every step helps. Mixture time density +0.26, helpful votes +0.90, catalog time prior +0.91, gate +0.40 (prior = catalog share) or +0.67 (prior = model mass), outside candidates +0.20 on top of the constant-prior gate. Best 0.85627 (m2e), +2.74 over the file submitted an hour earlier; the public standard error is about 0.4, the steps of 0.9 are clear, those of 0.2-0.4 are not on their own. The memory side did not lose under the gate. m2e with outside candidates has not been tried.
- With m2f an item from outside the candidates reaches the top-10 for 10% of the test queries (17% of val queries, where all of them are wrong).

Dedicated review-to-review bi-encoder, arm `rm_base` (`src/review_match.py`, laptop RTX 4060, 3 epochs, 43 min, peak 76 C):

| check | BM25 | retrieval bi-encoder (chunks, LSE) | `rm_base` |
|---|---|---|---|
| held-out 2 + 3 split, 2,000 items, R@1 / R@10 | - | - | 0.068 / 0.211 before training -> 0.393 / 0.746 |
| best review match == meta rank-1, test minus val | +0.0960 | +0.089 | +0.0955 |
| time judge: the train candidate that meta + 0.5 BM25 + 1.0 dense ranks first has a time LLR > 0, test minus val (BM25 only: +0.158, no review score: +0.140) | - | +0.156 | +0.162 |

- Training works (held-out R@1 0.07 -> 0.39) but on the real task the new model is level with BM25 and with the retrieval bi-encoder. Arm `rm_ft` (started from the retrieval bi-encoder) is still training.

## Tuning around m2e and the review bi-encoder score (2026-12-13 00:27-00:35, CPU, `src/probes/fuse_grid.py`)

`fuse_grid.py` computes the features once and applies several settings; it reproduces `m2e` and `m2f` byte for byte. Base = `m2e` (teacher; mixture time density; BM25 0.5, time 0.5, helpful 0.5; catalog time prior 1.0; gate with the model-mass prior; hubness tau 2, lam 0.5), one change per file. `zd` = set-to-set score of the review-to-review bi-encoder `rm_base` (chunks, LSE), z-scored like the BM25 review score (`--dense outputs/rm/emb_rm_base.npz`).

| file | change from m2e | val R@10 (hubness) | Kaggle | vs m2e |
|---|---|---|---|---|
| m2e | - | 0.8385 | 0.85627 | |
| m3a | + 5 train items from outside the candidates | 0.8315 | 0.85909 | +0.28 |
| m3b | helpful weight 0.5 -> 1.0 | 0.8365 | 0.85527 | -0.10 |
| m3c | catalog time prior 1.0 -> 2.0 | 0.8290 | 0.85567 | -0.06 |
| m3d | time weight 0.5 -> 1.0 | 0.8380 | 0.85557 | -0.07 |
| m3e | + review length 0.5 + verified_purchase 0.5 | 0.8380 | 0.85819 | +0.19 |
| m3f | BM25 review weight 0.5 -> 1.0 | 0.8460 | 0.85416 | -0.21 |
| m3g | + bi-encoder review score 0.5 | 0.8390 | 0.85899 | +0.27 |
| m3h | + bi-encoder review score 1.0 | 0.8420 | 0.85920 | +0.29 |
| m4b | m3a + m3h | 0.8365 | 0.86322 | +0.70 |
| m4a | m3a + m3e + m3h | 0.8375 | **0.86554** | +0.93 |

- No single change is outside the public noise (about 0.4), but the three positive ones add up when combined: +0.28, +0.19, +0.29 -> +0.93 together.
- The weights already in use (time 0.5, helpful 0.5, catalog prior 1.0, BM25 0.5) are at or near their best: doubling any of them loses 0.06-0.21.
- Val (non-memory side only) does not rank these files: m3f has the best val and the worst Kaggle score, m3a the reverse.
- `rm_ft` (bi-encoder started from the retrieval bi-encoder): held-out R@1 0.377 before training (the retrieval bi-encoder itself), 0.407 / 0.421 after epochs 1 / 2; still training.

### The same settings on the pseudo-label cross-encoder (2026-12-13 00:48, user request)

`python src/probes/fuse_grid.py final_ce outputs/aws_results/results_1212_0853/outputs --dense outputs/rm/emb_rm_base.npz --set ...` (temperature fitted on val: 1.2).

| file | setting | cross-encoder | val R@10 (hubness) | Kaggle | teacher with the same setting |
|---|---|---|---|---|---|
| m5b | as m2e | final CE (train + pseudo labels) | 0.8380 | 0.85718 | 0.85627 (+0.09) |
| m5a | as m4a | final CE (train + pseudo labels) | 0.8370 | **0.86927** | 0.86554 (+0.37) |

- The pseudo-label cross-encoder is ahead in both pairs, as in every earlier pair but one (0.75969 vs 0.75727, 0.78205 vs 0.77721, 0.78547 vs 0.78185, 0.78970 vs 0.78446, 0.82818 vs 0.82656), by 0.1-0.5. Each difference is within the public noise; the direction is consistent.

### Second review bi-encoder arm `rm_ft` (finished 2026-12-13 00:59; started from the retrieval bi-encoder, 3 epochs, 43 min, peak 78 C)

| check | BM25 | `rm_base` | `rm_ft` |
|---|---|---|---|
| held-out 2 + 3 split, R@1 / R@10 | - | 0.393 / 0.746 | 0.377 / 0.755 before training -> 0.424 / 0.769 |
| best review match == meta rank-1, test minus val | +0.0960 | +0.0955 | +0.1007 |
| best review match in the meta top-10, test minus val | +0.1310 | +0.1221 | +0.1083 |

- Kaggle (2026-12-13 01:13, final CE, the `m5a` setting): `rm_base` 0.86927 (m5a), `rm_ft` **0.86947** (m6a), the two averaged 0.86816 (m6b). The three are the same within noise: the second encoder and the average add nothing.
- `rm_ft` is level with `rm_base` and BM25 on the label-free checks. Files with the best setting (`m5a`) were built as: `m6a` (rm_ft instead of rm_base; top-10 set differs from m5a in 21% of the rows) and `m6b` (the two encoders averaged; 16%), both in `outputs/aws_results/results_1212_0853/outputs/submissions/`.
- Facts behind the helpful-vote signal (train reviews): 32.5% have 0 votes, 22.8% have 5 or more. If 4 reviews of an item all have 0 votes, the 5th has 0 votes 82% of the time (32.7% overall); if 4 all have >= 5 votes, the 5th has >= 5 votes 91% of the time (22.8% overall). Correlation of an item's mean log votes with its median review year: -0.29.

## Catalog text -> review time: ridge vs MLP vs fine-tuned BERT (2026-12-13 01:13-01:28, laptop RTX 4060, `src/probes/cat_time_models.py`)

All fitted on the 18,000 train-split items (target: median timestamp of the item's 5 train reviews, in years), tested on the 2,000 val items. Downstream: val R@10 of `meta + beta * Lcat` with the train-split items removed (teacher; 0.8010 without the prior). Residual densities here come from the val residuals of each model (the ridge inside `two_case.py` uses 5-fold out-of-fold residuals instead: 0.8110 at beta 1).

| model | val R2 | residual std (y) | mean abs. error (y) | val R@10, beta 1.0 | beta 1.5 |
|---|---|---|---|---|---|
| ridge on TF-IDF (1-2 grams, 400k features) | 0.484 | 2.35 | 1.79 | 0.8110 | 0.8115 |
| MLP on the same TF-IDF (256 -> 64 -> 1, epoch picked on 2,000 held-out train items) | 0.479 | 2.36 | 1.78 | 0.8125 | 0.8150 |
| bert-base-uncased, mean pooling + linear head, 3 epochs, <= 256 tokens (10 min) | 0.525 | 2.26 | 1.67 | 0.8195 | 0.8210 |
| average ridge + MLP | 0.492 | 2.33 | 1.77 | 0.8105 | 0.8120 |
| average BERT + ridge | 0.565 | 2.16 | 1.63 | 0.8170 | 0.8205 |
| average BERT + MLP | 0.566 | 2.16 | 1.62 | 0.8150 | 0.8170 |
| average of the three | 0.556 | 2.18 | 1.65 | 0.8150 | 0.8165 |

- The MLP equals ridge (same input, 18,000 examples: nothing for the extra capacity to learn; its held-out loss is best after 2 epochs). BERT reads the text itself and is better (R2 0.525; 0.509 / 0.546 / 0.519 after epochs 1 / 2 / 3, so about +-0.02 of noise).
- Averaging BERT with a TF-IDF model gives the best R2 (0.565): the two make different errors. Ridge + MLP barely moves (0.492): the same errors.
- Downstream the BERT-based priors are 0.5-1.0 points above ridge (10-20 of 2,000 queries); the differences among them are noise.
- First run: the BERT part stopped at step 1 with a dtype error (linear head inside autocast, loss outside); fixed by pooling in float32 outside the autocast block. The keep-awake call of these two runs failed (PowerShell parsed 0x80000003 as a negative int); the runs finished anyway.

### The time regressors inside the best setting (2026-12-13 01:38, Kaggle; `fuse_grid.py final_ce ... --dense outputs/rm/emb_rm_base.npz --cat_pred outputs/cat_time/cat_time_<model>.npz`)

Setting of `m5a` (0.86927 with the built-in ridge and its out-of-fold residuals); only the time prediction of the non-train side and its weight change. Val = non-memory side, hubness tau 2, lam 0.5.

| time prediction | weight 1.0: file, val, Kaggle | weight 1.5: file, val, Kaggle |
|---|---|---|
| ridge (control: same model as m5a, residual densities from the val items) | m7r, 0.8345, 0.86806 | m7rx, 0.8315, 0.86866 |
| BERT | m7a, 0.8395, 0.86735 | m7ax, 0.8390, 0.86514 |
| average BERT + ridge | m7b, 0.8435, 0.86786 | m7bx, 0.8405, 0.86826 |
| average of the three | m7c, 0.8370, 0.86937 | m7cx, 0.8365, **0.86987** |

- No gain: all eight files are within 0.865-0.870, the same range as m5a / m6a (0.86927 / 0.86947). A regressor with R2 0.57 instead of 0.48 does not move the leaderboard score; the +0.5 to +0.9 on val was noise or specific to val.
- The control (m7r, 0.86806 vs m5a 0.86927) shows that the way the residual densities are estimated is itself worth about 0.1, as much as any difference between the models.

### What is left? Unused structure, loss breakdown, prior and hubness variants (2026-12-13 11:14, CPU, no submission)

Scripts: `src/probes/unused_structure_probe.py`, `loss_breakdown_probe.py`, `prior_hub_variants.py`. Setting of `m5a` (final CE); val = non-memory side, hubness tau 2, lam 0.5 unless stated.

Unused structure (provided data only):

| check | result |
|---|---|
| `item_id` format | `I00000`-`I49999`, anonymised; catalog sorted by id |
| corr(catalog position, median review year) / corr(train row, catalog position) | -0.013 / 0.013 |
| same category between catalog-adjacent train items | 0.0052 (random 0.0058) |
| five reviews in time order inside an instance (train / test) | 0.0083 / 0.0080 (chance 0.0083) |
| test query vs the train item ranked first: P(test review is later) | 0.494; all five later 1.0%, all five earlier 1.5% |
| identical timestamp or identical review text between them | 0 / 0 |

Where the val loss sits (2,000 queries, none of them a memory query):

| gold position | share |
|---|---|
| rank 1 | 0.4175 |
| 2-10 | 0.4195 |
| 11-30 | 0.0855 |
| 31+ (in the 100 candidates) | 0.0130 |
| not in the candidates | 0.0645 |

- Oracle gate (p = 0 for every val query): 0.8370 -> 0.8610. Of the 197 queries with the gold at 11+, 29% would be in the top ten without the train items above it.
- By query length (words in the five reviews, quartiles): 0.787 / 0.819 / 0.865 / 0.881; gold in the candidates 0.914 / 0.922 / 0.937 / 0.970.
- Share of memory queries: at every val quantile from 2% to 50% of the gate statistic, the test share (against the 18k memory) is 0.59-0.66 of the val share, i.e. 0.37-0.41 of the test queries are memory queries for the 18k memory (0.41-0.45 for all 20k items). The assumed 0.36 / 0.40 holds.
- Test, rank 1: a train item in 61.1% of the queries (val 33.5%); 26.7% of the test queries share their rank-1 item with another query (34.8% when it is a train item, 13.9% otherwise).

Catalog text -> other review fields (ridge on the same TF-IDF, used on the non-train side like the time prior):

| field (per-instance mean) | OOF R2 | val, weight 0.5 | val, weight 1.0 |
|---|---|---|---|
| none (m5a) | | 0.8370 | |
| log helpful votes | 0.156 | 0.8360 | 0.8345 |
| log review length | 0.230 | 0.8360 | 0.8355 |
| rating | 0.065 | 0.8360 | 0.8365 |
| verified share | 0.084 | 0.8345 | 0.8365 |
| all four | | 0.8350 | 0.8375 |

Prior and hubness variants (files written; only m8e submitted, 2026-12-13 11:32):

| file | change from m5a | val | val + hubness | test rank-1 shared |
|---|---|---|---|---|
| m5a | | 0.7910 | 0.8370 | 0.262 |
| m8a / m8b / m8c | assumed share of memory queries 0.5 / 0.6 / 0.7 | 0.7790 / 0.7670 / 0.7520 | 0.8030 / 0.7775 / 0.7520 | 0.300 / 0.340 / 0.380 |
| m8d | hubness tau 1.2 | 0.7910 | 0.7985 | 0.233 |
| m8e | hubness lam 0.75 (**submitted: Kaggle 0.86816**, m5a 0.86927) | 0.7910 | 0.8385 | 0.225 |
| m8f | tau 1.2, three row/column rounds | 0.7910 | 0.7625 | 0.107 |

- No new signal. The catalog text explains little of the votes, length, rating and verified share, so these cannot serve as a prior the way time does.
- A larger assumed share of memory queries costs 3.4-8.5 points on the non-memory side; the data support about 0.40.

### First-stage ceiling (2026-12-13 11:38, laptop GPU 3.5 min, `src/probes/first_stage_ceiling.py`)

Val 2,000 queries, full ranking of the 50,000 items. Bi-encoder = local `ft_bert_listwise_neg3_ep8` (the c510 checkpoint of the final run is not on the laptop; both give hybrid R@100 0.936-0.938).

| ranking | R@10 | R@30 | R@50 | R@100 | R@200 | R@300 | R@500 | R@1000 |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.4845 | 0.6715 | 0.7470 | 0.8415 | 0.9015 | 0.9290 | 0.9525 | 0.9750 |
| dense | 0.5180 | 0.6775 | 0.7585 | 0.8555 | 0.9170 | 0.9505 | 0.9740 | 0.9885 |
| hybrid (alpha 0.3) | 0.6620 | 0.8110 | 0.8725 | 0.9380 | 0.9705 | 0.9825 | 0.9925 | 0.9950 |
| hybrid + 0.15 x catalog time prior | 0.6670 | 0.8195 | 0.8780 | 0.9440 | 0.9730 | 0.9845 | 0.9925 | 0.9950 |
| hybrid + 0.5 x catalog time prior | 0.6695 | 0.8275 | 0.8865 | 0.9460 | 0.9755 | 0.9835 | 0.9920 | 0.9950 |

- The 124 queries the hybrid top-100 misses: gold at hybrid rank 101-200 in 52%, 201-500 in 36%, 501-2000 in 8%, beyond in 4%. Union of the BM25, dense and hybrid top-100 lists: 0.9640.
- The time prior at stage 1 brings back 0.6-0.8 points of R@100.
- Share of gold items that reach the final top ten (m5a setting), by their rank in the candidate list: 1-10 0.984 (1,328 queries), 11-30 0.806 (310), 31-50 0.616 (125), 51-75 0.414 (70), 76-100 0.289 (38).
- Estimate (not run): gold items that newly enter near rank 100 reach the top ten at most 0.29 of the time. Time prior at stage 1: 0.7 x 0.29 = +0.2 on the non-memory side, about +0.1 on Kaggle. Depth 200 / 300: 3.3 / 4.5 points of new gold x 0.15-0.29 = +0.5 to +1.0 on the non-memory side, +0.3 to +0.6 on Kaggle at best, for one more cross-encoder scoring pass per extra 100 candidates.

### Hybrid score in the fusion, and a bias in the val number "with hubness" (2026-12-13 11:51, CPU, `src/probes/hub_val_pool_probe.py`)

Gold item in the top ten, by its rank in the hybrid candidate list (val, the 100 candidates only; the last column is the full m5a setting from `first_stage_ceiling.py`):

| hybrid rank of the gold | queries | CE alone | CE + hybrid (w 1) | final (m5a) |
|---|---|---|---|---|
| 1-10 | 1,328 | 0.840 | 0.959 | 0.984 |
| 11-30 | 310 | 0.474 | 0.484 | 0.806 |
| 31-50 | 125 | 0.408 | 0.256 | 0.616 |
| 51-75 | 70 | 0.329 | 0.157 | 0.414 |
| 76-100 | 38 | 0.263 | 0.053 | 0.289 |
| all | 2,000 | 0.6730 | 0.7345 | |

- Both effects exist: the CE alone already finds deep gold items far less often (0.84 -> 0.26; corr of the two z-scores 0.45), and adding the hybrid score pushes them further down (0.26 -> 0.05) while lifting the shallow ones (0.84 -> 0.96). The net of the fusion is +6.2 points.
- Other ways of adding the hybrid score (val R@10 without train items / two-case + gate, no hubness): z with w 1 (used) 0.8040 / 0.7910; w 0.5 0.8005 / 0.7890; w 1.5 0.8050 / 0.7855; clipped above 1 0.7995 / 0.7915; clipped below 0 0.8025 / 0.7880; sqrt 0.8045 / 0.7940; -0.5 log rank 0.8000 / 0.7890; CE alone 0.7680 / 0.7565. No variant beats the plain sum by more than noise.

**Bias in "val with hubness".** `fuse_grid.py` (and the val numbers "hub" above since the two-case rule) pools the val queries with the test queries scored against all 20,000 memory items. For those test queries the val gold items are memory items: their column mass is small, so they are penalised less than a real non-memory item would be. Pool B scores the test queries against the 18,000 train-split memory instead, so the val items are non-memory for every query.

Val R@10 of the m5a setting, pool A (used so far) / pool B (clean); 0.7910 without hubness:

| tau | lam 0.25 | lam 0.5 | lam 0.75 | lam 1.0 |
|---|---|---|---|---|
| 1.5 | 0.8090 / 0.7940 | 0.8140 / 0.7900 | 0.8100 / 0.7760 | 0.7875 / 0.7500 |
| 2 | 0.8215 / 0.7960 | **0.8370 / 0.7865** | 0.8385 / 0.7730 | 0.8300 / 0.7390 |
| 3 | 0.8365 / 0.7940 | 0.8610 / 0.7755 | 0.8690 / 0.7550 | 0.8650 / 0.7060 |
| 4 | 0.8495 / 0.7925 | 0.8735 / 0.7690 | 0.8810 / 0.7280 | 0.8735 / 0.6590 |
| 8 | 0.8620 / 0.7805 | 0.8715 / 0.7235 | 0.8600 / 0.6370 | 0.8325 / 0.5405 |

- The 0.8370 reported for m5a is 0.7865 on the clean pool: on the non-memory side hubness reduction does nothing on val (0.7910 -> 0.7865). All "val, with hubness" numbers of the two-case tables are too high by about 5 points; the Kaggle scores are not affected, and the columns without hubness are correct.
- Consequence for the estimate of the two sides: non-memory side about 0.79 (val), so the memory side must be well above 0.9 for Kaggle 0.869 (back-of-envelope, share 0.42: 0.98; the test non-memory side may also be better than val).
- Per-side strength (lam for train items / other items, tau 2; val on pool B; test files `m9*`, none submitted yet): 0.25 / 0.25 (m9a) 0.7960; 0.5 / 0 (m9b) 0.7865; 1.0 / 0 (m9c) 0.7630; 0 / 0.5 (m9d) 0.7935; 0.5 / 0.25 (m9e) 0.7905; 0.75 / 0.25 (m9f) 0.7805; no hubness (m9h) 0.7910. The column sum is normalised by the global maximum, so a per-side lam also shifts one side against the other; only Kaggle can judge these.

Hubness strength on Kaggle, m5a setting, tau 2 (2026-12-13 12:08):

| lam | file | val, clean pool | Kaggle |
|---|---|---|---|
| 0 (no hubness) | m9h | 0.7910 | 0.85204 |
| 0.25 | m9a | 0.7960 | 0.86353 |
| 0.5 | m5a | 0.7865 | **0.86927** |
| 0.75 | m8e | 0.7730 | 0.86816 |

- Hubness reduction is worth +1.72 on Kaggle in the final setting and lam 0.5 stays. Val (non-memory queries only) shows none of it, so the gain is on the memory side or in the balance between the two sides.

### Room on the non-memory side (2026-12-13 12:12, CPU, `src/probes/nonmemory_room_probe.py`)

Val, m5a setting, two-case + gate, no hubness (0.7910).

| gold rank | 1 | 2-3 | 4-10 | 11-15 | 16-20 | 21-30 | 31+ | not in the list |
|---|---|---|---|---|---|---|---|---|
| share | 0.3950 | 0.2065 | 0.1895 | 0.0515 | 0.0295 | 0.0355 | 0.0280 | 0.0645 |

- R@10 / R@15 / R@20 / R@30: 0.7910 / 0.8425 / 0.8720 / 0.9075. Without any train item (perfect gate): 0.8170 / 0.8605 / 0.8870, R@1 0.5020.
- By length of the gold item's catalog text (quartiles, without train items): 0.815 / 0.820 / 0.824 / 0.810. The 190 item tokens the CE sees are not a limit.
- By query length (quartiles): 0.759 / 0.785 / 0.836 / 0.889. Short item + short query 0.774, long item + short query 0.768, short item + long query 0.868, long item + long query 0.858.
- Non-train items above a gold at 11+: 2.3% carry the gold item's store name (the confusions are not within a brand).

Confident predictions (rank-1 posterior from the two-case rule):

| posterior >= | val: share of queries | val: rank 1 correct | test queries | of them train items / other items |
|---|---|---|---|---|
| 0.7 | 0.306 | 0.721 | 7,806 | 5,373 / 2,433 |
| 0.8 | 0.237 | 0.823 | 6,184 | 4,234 / 1,950 |
| 0.9 | 0.171 | 0.909 | 4,403 | 2,961 / 1,442 |
| 0.95 | 0.129 | 0.934 | 3,339 | 2,272 / 1,067 |
| 0.99 | 0.070 | 0.972 | 1,786 | 1,270 / 516 |

- The posterior is close to calibrated on val. A second self-training round would have 4,403 test labels at about 91% precision (the first round used 2,693), but only 1,442 of them are non-train items.
- Removing confidently claimed items from the other queries (hard version of hubness reduction): val can only test claims on train items (a val item can truly be the answer of a test query, 5% of the val gold items are claimed at 0.95): 0.7910 -> 0.7920-0.7975. Test files `m10a`-`m10d` (thresholds 0.95 / 0.9 / 0.8 / 0.7; 0.27-0.70 of the ten places change per query) written, not submitted: a wrong claim costs the true owner its item, and the estimated loss is as large as the gain.

## roberta-base cross-encoder, pilot (2026-12-13 12:17-13:36, laptop RTX 4060, `src/probes/backbone_local.sh`)

Question: is a base-size cross-encoder with another pretraining a useful ensemble partner for bert-base-uncased? Same recipe and budget as the bert-base pilot `tta_shuf` (pass 0); only `--init roberta-base` changes. `google/electra-base-discriminator` was dropped before training: its model card does not name the pretraining data of the released Base checkpoint.

| model | train loss, end of epoch 1 / 2 | CE alone R@10 | CE + hybrid R@10 (best w) |
|---|---|---|---|
| bert-base-uncased (`tta_shuf`, pass 0) | 1.66 / 1.34 | 0.6670 | 0.7015 |
| roberta-base (`bb_roberta`) | 2.11 / 2.09 | 0.2865 | 0.6500 (w 2.0; hybrid alone 0.6640) |

- The model never left chance level: the loss stayed at ln 8 = 2.08 for all 2,000 steps, and 0.2865 is what a random order of 30 candidates gives (0.33). This is a failed optimisation, not a measurement of the backbone.
- The weights were loaded correctly (load report: only `lm_head.*` unexpected, `pooler.dense.*` missing and newly initialised).
- Three 400-step checks (train 1,600, 1 epoch, loss every 50 steps), all still at chance at step 400: head on the raw [CLS] state instead of the untrained pooler (`--raw_cls`, lr 2e-5) 2.075; lr 5e-5 with the pooler 2.087; both 2.122. bert-base is at 1.81 after 300 steps.
- Same symptom as DeBERTa-v3-base (chance level for the first 500 steps, F23). The two backbones without a sentence-pair pretraining task do not start in this recipe (listwise loss over 1 positive + 7 hard negatives, 4 queries per step); bert-base and bert-large (NSP) start within 100-200 steps.
- 20 min per epoch, val scoring 9 min, peak 78 C.

## The per-query p without the assumed share (2026-12-13 15:44, CPU 12 s, `src/probes/gate_free_probe.py`, no submission yet)
Question: the gate converts the density ratio test / val of D into a likelihood ratio with the share of memory queries in the test pool set to the catalog share (18,000 / 50,000 = 0.36). What happens without that number? m5a setting, hubness tau 2, lambda 0.5 on the test files. Val holds no memory query, so val R@10 measures the non-memory side only (a smaller p always looks better there); the other columns describe the test file against m5a.

| file | p | val R@10 (non-memory, no hubness) | mean p val / test | train items in test top-10 | top-10 overlap with m5a | same rank-1 |
|---|---|---|---|---|---|---|
| m5a (= m11r) | gate, share 0.36 | 0.7910 | 0.242 / 0.439 | 2.29 | 10.00 | 1.000 |
| m11a | constant 0.5 | 0.7665 | 0.500 / 0.500 | 3.19 | 8.29 | 0.742 |
| m11b | constant 0.4 | 0.7735 | 0.400 / 0.400 | 3.05 | 8.36 | 0.763 |
| m11c | model mass on the train candidates, no gate | 0.7685 | 0.348 / 0.443 | 2.89 | 8.78 | 0.821 |
| m11d | evidence posterior as it is (LR = e^D) | 0.4890 | 0.881 / 0.940 | 5.63 | 6.36 | 0.688 |
| m11e | LR = e^D / mean_val e^D (val only) | 0.8170 | 0.003 / 0.026 | 0.22 | 7.76 | 0.441 |
| m11f | same with e^(0.5 D) | 0.8150 | 0.029 / 0.150 | 1.21 | 8.74 | 0.704 |
| m11g | same with e^(0.25 D) | 0.7845 | 0.258 / 0.414 | 2.52 | 9.34 | 0.918 |
| m11h / i / j / k | gate, share 0.20 / 0.30 / 0.45 / 0.55 | 0.8020 / 0.7925 / 0.7830 / 0.7805 | test 0.412 / 0.429 / 0.456 / 0.467 | 2.02 / 2.18 / 2.53 / 2.67 | 9.27 / 9.75 / 9.60 / 9.36 | 0.877 / 0.961 / 0.954 / 0.923 |
| m11l | gate, share estimated from the two samples (0.380) | 0.7895 | 0.251 / 0.444 | 2.34 | 9.89 | 0.987 |

- The share can be estimated instead of assumed: the CDF ratio test / val of D at the val 5% .. 50% points is 0.59-0.66 (median 0.62), so 1 - 0.62 = 0.38. The file is almost the same as m5a (same rank-1 for 98.7% of the queries).
- The gate is not sensitive to the share: 0.20 .. 0.55 keeps 9.3-9.75 of 10 predictions.
- Without the test pool there is no sample of memory queries (all 20,000 train items are different), so nothing can be fitted for the memory side. The raw evidence is far from calibrated (m11d, p near 0.9 for val queries that hold no memory answer; the text terms are z-scores, not likelihood ratios). Normalising on val alone (E_null[LR] = 1) leaves one free exponent that val cannot pick (m11e-g).
- What remains without any use of the test pool is no gate at all (m11a-c). The non-memory side loses 1.8-2.5 points on val; the memory side gets more places (2.9-3.2 train items in the top-10 against 2.3). Earlier Kaggle pair for the same step: 0.84953 without the gate, 0.85356 / 0.85627 with it (m2c -> m2d / m2e).

### Kaggle: m5a without the gate (submitted 2026-12-13 15:48 KST, user approved)

| file | p | Kaggle | change from m5a |
|---|---|---|---|
| m5a | gate (density ratio test / val, share 0.36) | 0.86927 | |
| m11c | model mass on the train candidates, no gate | 0.86343 | -0.58 |
| m11b | constant 0.4 (catalog share), no gate | 0.86030 | -0.90 |

- The gate is worth +0.6 to +0.9 in the final setting (it was +0.40 / +0.67 at the m2 stage). m11c uses no test query other than the one being ranked, apart from the hubness step.

## Aspect-enhanced retrieval, phrase transfer check (2026-12-13 18:08 KST, laptop CPU, 288 s)

Script: `src/probes/aspect_bridge_probe.py`. Lecture "Search 3" (Multi-Aspect Dense Retrieval, KDD 2022; TaxoIndex, EMNLP 2024). The topic part was measured before (F5: predicted leaf category +0.0, true leaf +1.25 on the hybrid, +0.3 on the final). This is the phrase part in label-transfer form, no network trained: item phrases = TF-IDF 1-2 grams of title + store + features (50,000 x 400,000, 154 terms per item); predicted phrases of a query = softmax-weighted sum of the phrase vectors of the gold items of its nearest train queries; aspect score = dot product with a candidate. Val 2,000 against the 18,000 train-split pairs, no hubness. "self" lets a train candidate that is a neighbour's gold item count its own vector; "no self" removes that term. 16 settings: neighbours by review BM25 or BM25 + review bi-encoder, k 5 / 20 / 100, T 1 / 3.

| measure | base | with the aspect score (range over the settings) |
|---|---|---|
| aspect score alone, R@10 / R@100 | | 0.08-0.23 / 0.52-0.70 (best 0.2290 / 0.6935: BM25 + dense, k 20, T 1, no self) |
| same, non-train items only | | 0.22-0.31 / 0.73-0.82 |
| gold in its top-100 for the 129 queries the hybrid top-100 misses | | 26-40% |
| hybrid + a z(aspect), held-out a | 0.6640 | 0.6600-0.6680 |
| CE + hybrid + a z(aspect), "self" | 0.7345 | 0.7325-0.7345 |
| CE + hybrid + a z(aspect), "no self" | 0.7345 | 0.7365-0.7485 (best: BM25 + dense, k 20, T 1, a 0.5) |
| ranking without train items (+ catalog prior) + a z(aspect) | 0.8170 | 0.8100-0.8205 (in-sample best 0.8250) |

- The +0.2 to +1.4 on "CE + hybrid" appears only in the "no self" form and is gone once train items are removed from the ranking (-0.7 to +0.35, inside the val noise of about 1 point). So the score mostly pushes train candidates down, which the two-case rule already does; it adds no fine-grained matching.
- Not run: the score inside the full two-case + gate pipeline, the test file, a multi-task bi-encoder with aspect heads (GPU). No submission.

## Domain-adaptive pretraining of bert-base-uncased, pilot (2026-12-13 16:59-18:32, laptop RTX 4060, `src/probes/dapt_local.sh`)

Step 1 (`src/probes/dapt_pretrain.py`, 40.8 min): BertForPreTraining from bert-base-uncased, masked language modelling (15%) + a same-source pair task on the provided text only. Pairs: catalog (title + store vs features + description of the same / another item) and review sets of train + test (one review vs another review of the same / another set), 2 pairs per set, 129,716 pairs, 1 epoch = 4,053 steps, batch 32, max length 256, lr 5e-5. MLM loss 2.94 -> 2.01, pair accuracy 0.79 -> 0.93 (step 100 -> 4,053). No label is used; encoder + pooler saved to `outputs/ab/dapt_bert`.

Step 2 (51 min): the bert-base cross-encoder pilot `tta_shuf` (pass 0) with `--init` changed and nothing else (hybrid_c510, chunks <= 320, hn3f, review shuffle, first 4,000 train queries, 2 epochs, val top-30). Pass mark set before the run: CE + hybrid >= 0.7115.

| model | CE alone R@10 | CE + hybrid R@10 (w=1) | R@1 (w=1) | train loss ep 1 / 2 |
|---|---|---|---|---|
| bert-base-uncased (`tta_shuf`, pass 0) | 0.6670 | 0.7015 | 0.3640 | 1.66 / 1.34 |
| + domain-adaptive pretraining (`dapt_ce`) | 0.6880 | 0.7130 | 0.3825 | 1.48 / 1.13 |
| difference, paired bootstrap 95% | +2.15 [+0.70, +3.55] | +1.15 [+0.10, +2.20] | +1.85 [+0.70, +3.00] | |
| bert-large-uncased (`large_hn3f_shuf2`), for reference | 0.6890 | 0.7105 | 0.3705 | 1.56 / 1.23 |

- Passed, narrowly. Same size of gain as bert-large (dapt - large: -0.20 [-1.65, +1.15] alone, +0.25 [-0.80, +1.25] with the hybrid) at the cost of bert-base.
- Hybrid weight 0.25 / 0.5 / 0.75 / 1.0 / 1.5 / 2.0: base 0.6890 / 0.7005 / 0.7030 / 0.7015 / 0.7045 / 0.6975, dapt 0.7000 / 0.7110 / 0.7130 / 0.7130 / 0.7090 / 0.7095. Best against best (base at w 1.25: 0.7055): +0.75 [-0.35, +1.80], interval includes 0.
- With the hybrid, 68 queries gained and 45 lost. By query length (CE + hybrid, base -> dapt): < 150 words 0.6547 -> 0.6323 (n 223), 150-250: 0.6684 -> 0.7005, 250-400: 0.6822 -> 0.6822, >= 400: 0.7645 -> 0.7802.
- Ensembles with the hybrid: base + dapt 0.7115 (no better than dapt alone), dapt + large 0.7170 (+1.55 [+0.55, +2.55] over base).
- Not measured: full-size training (18,000 + pseudo labels, 3 epochs), the two-case rule and the test file. Earlier pilot gains shrank at full size (old concat CE next to the full teacher: +0.5 to +1.0 -> inside the noise). Peak GPU temperature 76 C.

## Score propagation over an item graph (a GNN layer without learned weights), CPU (2026-12-13 21:48 KST)

User question: is there room for a GNN. Edges the data offers: text similarity between items and same store. There are no interaction edges (every train item has exactly one query; 30,000 catalog items have no labelled edge). Scripts: `src/probes/graph_smooth_probe.py` (val, three bases, 25 s), `src/probes/graph_final_probe.py` (inside the full m5a pipeline, val + test files, 81 s).

meta' = meta + b A meta. A averages over the k nearest of the 100 candidates by TF-IDF cosine of title + store + features (weights = cosine, rows sum to 1). Val 2,000, no hubness; b picked on one half of val and scored on the other.

| base (val R@10) | text kNN 5 | text kNN 20 | text kNN 50 | all candidates | same store |
|---|---|---|---|---|---|
| hybrid, 0.6640 (1 hop / 2 hops) | 0.6715 / 0.6700 | 0.6730 / 0.6715 | 0.6710 / 0.6745 | 0.6740 / 0.6750 | 0.6635 / 0.6610 |
| CE + hybrid, 0.7345 | 0.7345 / 0.7355 | 0.7425 / 0.7375 | 0.7390 / 0.7395 | 0.7340 / 0.7345 | 0.7305 / 0.7320 |
| no train items + catalog prior, 0.8170 | 0.8245 / 0.8240 | 0.8290 / 0.8280 | 0.8220 / 0.8275 | 0.8225 / 0.8205 | 0.8170 / 0.8165 |

- Smoothing over text neighbours helps a little on every base (hybrid +0.6 to +1.1, no-train +0.35 to +1.2; best single: kNN 20, 1 hop, b 1.0: +1.20 [+0.40, +2.00]). The opposite sign (a candidate must beat its neighbourhood, b < 0) loses 0.5-2 points everywhere. Same-store edges add nothing.

Inside the full pipeline (two-case rule, gate, t refitted; reference reproduces m5a byte for byte). Val = non-memory side, no hubness; test files with hubness tau 2, lam 0.5, compared with m5a:

| file | k, edges, b | val R@10 | change, paired bootstrap 95% | train items in test top-10 | overlap /10 | same rank-1 |
|---|---|---|---|---|---|---|
| m12r (= m5a) | none | 0.7910 | | 2.29 | 10.00 | 1.000 |
| m12a / b / c | 20, side, 0.5 / 1.0 / 1.5 | 0.7955 / 0.7970 / 0.7965 | +0.45 [+0.00, +0.90] / +0.60 [-0.05, +1.30] / +0.55 [-0.25, +1.30] | 2.25 / 2.30 / 2.24 | 9.35 / 8.90 / 8.52 | 0.945 / 0.902 / 0.864 |
| m12d / e / f | 20, all, 0.5 / 1.0 / 1.5 | 0.7975 / 0.8010 / 0.7975 | +0.65 [+0.15, +1.15] / +1.00 [+0.25, +1.70] / +0.65 [-0.20, +1.55] | 2.24 / 2.16 / 2.12 | 9.26 / 8.77 / 8.39 | 0.946 / 0.909 / 0.877 |
| m12g / h / i | 50, side, 0.5 / 1.0 / 1.5 | 0.7955 / 0.7925 / 0.7925 | +0.45 [+0.05, +0.85] / +0.15 [-0.40, +0.75] / +0.15 [-0.45, +0.80] | 2.26 / 2.31 / 2.29 | 9.55 / 9.23 / 8.96 | 0.957 / 0.927 / 0.904 |
| m12j / k / l | 50, all, 0.5 / 1.0 / 1.5 | 0.7960 / 0.7990 / 0.8010 | +0.50 [+0.15, +0.90] / +0.80 [+0.30, +1.35] / +1.00 [+0.35, +1.70] | 2.23 / 2.21 / 2.15 | 9.49 / 9.15 / 8.89 | 0.961 / 0.936 / 0.916 |

("side" = edges only inside the train candidates or inside the non-train candidates; "all" = between any two candidates.)
- All 12 settings are above m5a on val (+0.15 to +1.00); 12 settings were tried, so the best is optimistic. Not measured: the memory side and the interaction with hubness reduction (val cannot, F46). No submission yet.

### Kaggle: m5a + score propagation over the item graph (submitted 2026-12-13 21:52 KST, user approved)

| file | k, edges, b | val R@10 (non-memory, no hub) | Kaggle | change from m5a |
|---|---|---|---|---|
| m5a | none | 0.7910 | 0.86927 | |
| m12d | 20, all, 0.5 | 0.7975 (+0.65) | 0.87037 | +0.11 |
| m12e | 20, all, 1.0 | 0.8010 (+1.00) | 0.86796 | -0.13 |
| m12l | 50, all, 1.5 | 0.8010 (+1.00) | 0.86806 | -0.12 |

- The val gain did not carry over: all three are within the noise of the public score, and the two with the larger val gain are slightly below. Not yet separated: overlap with hubness reduction, a loss on the memory side, or a val gain that was selection noise.

### Category edges in the item graph (2026-12-13 22:23 KST, user question; `src/probes/graph_smooth_probe.py`, CPU 2 min)

Only the 20,000 train items have a category, so every other item gets the leaf predicted from its text (TF-IDF + logistic classifier trained on the train-split items, as `src/category_signal.py`; 0.7755 right on the val gold items, which it never saw). Train-split items keep the true leaf. Same propagation as above, b held out; a candidate shares its (predicted) leaf with 45.9 of the other 99 candidates and its level-3 parent with 63.8.

| edges | hybrid (0.6640), 1 hop / 2 hops | CE + hybrid (0.7345) | no train items + catalog prior (0.8170) |
|---|---|---|---|
| text kNN 20 (reference) | 0.6730 / 0.6715 | 0.7425 / 0.7375 | 0.8290 / 0.8280 |
| same leaf | 0.6640 / 0.6640 | 0.7315 / 0.7345 | 0.8130 / 0.8130 |
| same level-3 parent | 0.6630 / 0.6620 | 0.7330 / 0.7320 | 0.8150 / 0.8150 |
| agreement of the leaf distributions | 0.6630 / 0.6635 | 0.7345 / 0.7335 | 0.8155 / 0.8150 |
| text kNN 20 inside the same leaf | 0.6670 / 0.6700 | 0.7320 / 0.7345 | 0.8245 / 0.8205 |
| text x leaf agreement, kNN 20 | 0.6670 / 0.6635 | 0.7330 / 0.7275 | 0.8160 / 0.8165 |
| text kNN 20 among other leaves only | 0.6635 / 0.6675 | 0.7345 / 0.7350 | 0.8155 / 0.8165 |

- Category edges alone add nothing (-0.4 to 0.0): half of the candidates of a query already share one leaf, so the edge says nothing the candidate list does not.
- The text edges that help are the ones inside a leaf (+0.75 on the no-train ranking; text neighbours in other leaves: -0.15), and the category filter does not improve on plain text kNN (+1.20). The text graph already contains the category and is finer.

### A trained GNN over the candidate graph, cross-fitted on val (2026-12-13 22:25 KST, user question; CPU 14 min)

Scripts: `src/probes/gnn_rerank_probe.py` (training, test scoring, files m13a-d), `src/probes/gnn_pipeline_check.py` (where the gain comes from, files m13e-h). Training data: the 1,660 val queries without a pseudo label (the cross-encoder never saw them), 5 folds, 3 seeds; every clean query is scored by models that did not train on it, the 340 others and the test queries by all 15. Graph: the non-train candidates of a query, edges to the 20 nearest by TF-IDF cosine. 2 attention layers, 16 dims, output = a correction added to meta (starts at 0). "MLP" = the same network without the neighbour sum.

Ranking without train items + catalog prior (val R@10, base 0.8170):

| model | all 2,000 | clean 1,660 (base 0.7831) |
|---|---|---|
| trained MLP, no graph | 0.8170 (+0.00 [-0.75, +0.80]) | 0.7837 (+0.06 [-0.84, +0.96]) |
| trained GNN | 0.8225 (+0.55 [-0.35, +1.45]) | 0.7898 (+0.66 [-0.42, +1.75]) |
| propagation without training, kNN 20, b 1.0 (from above) | 0.8290 (+1.20 [+0.40, +2.00]) | |

Inside the full pipeline (val = non-memory side, no hubness; base m5a 0.7910, mean p on val 0.242, train items in the val / test top-10 2.28 / 2.29):

| file | correction | val R@10 | mean p val / test | train items in top-10, val / test |
|---|---|---|---|---|
| m13a | GNN, as trained (mean -1.90 over the non-train candidates) | 0.7835 (-0.75 [-1.70, +0.20]) | | / 2.41 |
| m13c | GNN, centred per query | 0.8065 (+1.55 [+0.60, +2.50]) | 0.160 / 0.346 | 1.93 / 2.10 |
| m13e | GNN, mass of the non-train list kept, t 1.2 | 0.7935 (+0.25 [-0.70, +1.15]) | 0.241 / 0.444 | 2.55 / 2.39 |
| m13f | same, t refitted (1.3) | 0.7935 (+0.25 [-0.65, +1.15]) | 0.243 / 0.442 | 2.48 / 2.34 |
| m13g | GNN, order only (old scores in the new order) | 0.7945 (+0.35 [-0.50, +1.25]) | 0.241 / 0.443 | 2.23 / 2.29 |
| m13d | MLP, centred | 0.7965 (+0.55 [-0.25, +1.35]) | 0.204 / 0.408 | 1.98 / 2.17 |
| m13h | MLP, mass kept, t 1.2 | 0.7910 (+0.00 [-0.80, +0.75]) | 0.243 / 0.442 | 2.22 / 2.26 |

- The trained GNN does not beat the two-parameter propagation; the graph matters (GNN - MLP +0.55 [-0.25, +1.40]) but 1,300 training graphs are not enough to learn more than averaging.
- The +1.55 of the centred correction is mostly a shift of the balance between the two lists, not better ranking: p falls from 0.242 to 0.160 on val and fewer train items reach the top-10. The MLP, which gains nothing in ranking, gets +0.55 the same way. With the balance held (m13e-g) the GNN gain is +0.25 to +0.35, interval around 0. Val holds no memory query, so pushing train items out always looks like a gain there (F46).
- The same reading applies to the m12 files: m12e / m12l (val +1.00) put 2.16 / 2.15 train items into the test top-10 against 2.29, and scored -0.13 / -0.12 on Kaggle.
- No m13 file submitted.

## Aspect-enhanced bi-encoder by multi-task learning, pilot (2026-12-13 21:38-22:26, laptop RTX 4060, `src/probes/aspect_mtl_local.sh`)

The trained form of the aspect idea (lecture "Search 3": MTBERT of Multi-Aspect Dense Retrieval, index learning of TaxoIndex), after the training-free check above. The bi-encoder pilot `bi_chunks_c510` (bert-base-uncased, first 4,000 train queries, 3 epochs) plus two classification heads on the pooled vector (`src/probes/aspect_mtl_finetune.py`): topic = the 687 nodes of the taxonomy (labels of the 4,000 training queries only), phrase = 15 highest TF-IDF 1-2 grams of title + store + features per item (vocabulary 30,000); label of a query = the aspects of its gold item. loss = L_rank + lam (L_topic(Q) + L_topic(D) + L_phrase(Q) + L_phrase(D)). With the heads off the script follows the baseline run (loss at step 25: 3.5369 against 3.5392). Pass mark set before the run: hybrid R@100 >= 0.9260.

| run | dense R@10 / R@100 | hybrid a=0.3 R@10 / R@100 | leaf from reviews acc@1 / acc@5 | gold item's phrases in the predicted top-20 / top-100 |
|---|---|---|---|---|
| `bi_chunks_c510` (baseline) | 0.4255 / 0.8140 | 0.6145 / 0.9160 | | |
| `mtl_both01` (lam 0.1) | 0.4145 / 0.8105 | 0.6030 / 0.9130 | 0.5385 / 0.7880 | 0.2397 / 0.3800 |
| `mtl_both05` (lam 0.5) | 0.3885 / 0.8090 | 0.5880 / 0.9110 | 0.5660 / 0.8075 | 0.2451 / 0.3883 |

- Not passed: no gain at lam 0.1 (inside the ~1 point noise of this pilot), a loss at lam 0.5 (dense R@10 -3.7).
- The phrase head as a second score (mean log p of an item's phrases given the query): alone R@10 0.0490 / R@100 0.2865-0.2880; added to the hybrid it only loses (a=0.3 + 0.1 / 0.25 / 0.5 / 1.0 aspect, lam 0.1: R@10 0.5860 / 0.5330 / 0.4520 / 0.3255).
- The heads do learn. Predicted phrases for three val queries (gold title -> top-10): "I Love Lucy Mug ..." -> mug, gifts, coffee mug, tumbler, ceramic, ceramic mug, vandor, funny, licensed; "... Pasta Pot With Strainer Insert ..." -> pasta, pot, pots, quart, spaghetti, stock, iron, cast, strainer; "Can Opener Manual ..." -> opener, bottle opener, open cans, electric opener, cans, tin. They name the product type, which the retriever already finds; they do not name the product.
- Topic-only and phrase-only runs were not made (both together gave nothing and more weight hurt). Peak GPU temperature 79 C.

## A GNN over an item - category graph (lecture 15, Pinterest example), 2026-12-14 01:05-01:59, laptop RTX 4060

User question: connect the items of one category as a graph and train a GNN on it, as PinSage does with pins and boards. Two checks; both val only, nothing submitted.

### Candidate-graph GNN with category edges (`src/probes/gnn_category_probe.py`, 16 min)

The trained GNN of `gnn_rerank_probe.py` (nodes = the non-train candidates of a query, 5-fold cross-fit on the 1,660 clean val queries x 3 seeds, added to z(CE) + z(hybrid)), now with category edges. None of these nodes has a true category, so the leaf is predicted from the item text (TF-IDF + logistic classifier, 0.7755 right on the val gold items); a non-train candidate shares its leaf with 23.8 of the 54.7 others. R@10 of the ranking without train items + catalog time prior (base 0.8170):

| edges | all 2,000 | clean 1,660 |
|---|---|---|
| none (MLP, 5 features) | 0.8190 (+0.20 [-0.55, +1.00]) | 0.7861 (+0.30 [-0.66, +1.27]) |
| none (MLP + share of candidates with the node's leaf) | 0.8160 (-0.10 [-0.90, +0.70]) | 0.7831 (+0.00 [-0.96, +0.96]) |
| text, 20 nearest (as before; on GPU here, 0.8225 on CPU) | 0.8250 (+0.80 [-0.05, +1.70]) | 0.7928 (+0.96 [-0.12, +2.05]) |
| same predicted leaf | 0.8155 (-0.15 [-1.00, +0.70]) | 0.7831 (+0.00 [-1.08, +1.02]) |
| text + same leaf (two relations) | 0.8245 (+0.75 [-0.20, +1.70]) | 0.7922 (+0.90 [-0.24, +2.05]) |
| same leaf, gold item with its true leaf | 0.8180 (+0.10 [-0.75, +0.95]) | 0.7849 (+0.18 [-0.84, +1.27]) |
| text + same leaf, gold item with its true leaf | 0.8170 (+0.00 [-0.95, +0.95]) | 0.7831 (+0.00 [-1.20, +1.14]) |

- Category edges with a trained GNN: nothing. Leaf against text edges -0.95 [-1.90, +0.00]; text + leaf against text -0.05 [-0.90, +0.80]. A perfect leaf for the gold item does not change it.

### PinSage form: frozen content vectors + a layer over the item - category graph of the whole catalog (`src/probes/pinsage_category_probe.py`, 31 min)

Item = pin, category = board. Content vectors from the local bi-encoder `ft_bert_listwise_neg3_ep8` (frozen; 50,000 items, val and train queries, cached in `outputs/cache/pinsage_emb.npz`). Leaf of an item: true for the 18,000 train-split items, predicted for the rest (median 94 items per leaf, 728 per level-3 parent). Neighbour vectors of an item: mean of the other items of its leaf / of its level-3 parent / of its 10 nearest items inside the leaf / of its 10 nearest items in the whole catalog (no category, control). Columns R@10 / R@100; hybrid = 0.3 z(BM25) + 0.7 z(dense); "non-train only" ranks the gold item among the non-train items (val has no query whose answer is a train item, so a change that lowers train items looks like a gain in the other columns). Pass mark set before the run: hybrid R@100 +1.0 over the base and above the no-graph control.

Base: dense 0.5180 / 0.8555, hybrid 0.6620 / 0.9380; non-train only dense 0.6060 / 0.9135, hybrid 0.7450 / 0.9705. The 18,000 train queries are in-sample for the encoder (dense 0.7829 / 0.9800).

Part 1, no learned weight, e' = norm(e + a m), a picked on one half of val and scored on the other:

| neighbours | hybrid R@100 | hybrid R@100, non-train only | dense R@10 |
|---|---|---|---|
| leaf | 0.9445 (+0.65 [+0.15, +1.15]) | 0.9690 (-0.15 [-0.40, +0.10]) | 0.5170 (-0.10) |
| level-3 parent | 0.9385 (+0.05 [-0.55, +0.65]) | 0.9685 (-0.20 [-0.50, +0.10]) | 0.5180 |
| leaf, 10 nearest | 0.9400 (+0.20 [-0.30, +0.70]) | 0.9700 (-0.05 [-0.35, +0.25]) | 0.5180 |
| catalog, 10 nearest (no category) | 0.9435 (+0.55 [+0.00, +1.10]) | 0.9720 (+0.15 [-0.15, +0.45]) | 0.5180 |
| leaf, val gold items with their true leaf | 0.9440 (+0.60 [+0.10, +1.10]) | 0.9695 (-0.10 [-0.35, +0.15]) | 0.5170 |

- a < 0 (contrast with the category mean) loses everywhere: leaf, a = -0.25 / -0.5 / -1: hybrid R@100 0.9280 / 0.8890 / 0.6070.
- The +0.65 of the leaf mean is not there among the non-train items (-0.15): the train items, whose leaf is true, move down, and val rewards that.

Part 2, trained layer, cross-fitted on val (5 folds x 3 seeds, seed scores averaged), loss = softmax cross-entropy of q . e' / 0.05 over the catalog. "sage": e' = norm(e + U relu(V [e ; m ...])), 64 hidden units, U starts at 0, lr 2e-4. "diag": one weight per dimension and neighbour set, lr 5e-3. Checkpoints after 10 / 25 / 50 / 100 steps; the table gives the checkpoint with the best hybrid R@100 non-train only (ties: later), which favours every row equally, plus the 100-step row of the diag layer on the category graph.

| layer | neighbours | step | dense | hybrid | non-train only: dense | non-train only: hybrid |
|---|---|---|---|---|---|---|
| base | | | 0.5180 / 0.8555 | 0.6620 / 0.9380 | 0.6060 / 0.9135 | 0.7450 / 0.9705 |
| sage | none (MLP) | 10 | 0.5310 / 0.8630 | 0.6585 / 0.9400 | 0.6270 / 0.9180 | 0.7470 / 0.9705 |
| sage | leaf | 10 | 0.5315 / 0.8635 | 0.6590 / 0.9395 | 0.6270 / 0.9190 | 0.7490 / 0.9705 |
| sage | leaf + level 3 + leaf 10 nearest | 10 | 0.5340 / 0.8670 | 0.6585 / 0.9385 | 0.6295 / 0.9190 | 0.7510 / 0.9705 |
| sage | catalog, 10 nearest | 10 | 0.5310 / 0.8625 | 0.6570 / 0.9395 | 0.6275 / 0.9190 | 0.7480 / 0.9705 |
| sage | leaf, true leaf for the val gold items | 10 | 0.5315 / 0.8640 | 0.6590 / 0.9395 | 0.6270 / 0.9185 | 0.7480 / 0.9705 |
| sage | none + train queries | 10 | 0.5310 / 0.8625 | 0.6595 / 0.9400 | 0.6255 / 0.9175 | 0.7475 / 0.9705 |
| sage | leaf + level 3 + leaf 10 nearest + train queries | 10 | 0.5330 / 0.8660 | 0.6595 / 0.9385 | 0.6265 / 0.9190 | 0.7505 / 0.9710 |
| diag | none | 10 | 0.5200 / 0.8580 | 0.6620 / 0.9385 | 0.6110 / 0.9165 | 0.7470 / 0.9705 |
| diag | leaf + level 3 + leaf 10 nearest | 10 | 0.5240 / 0.8675 | 0.6610 / 0.9415 | 0.6180 / 0.9220 | 0.7480 / 0.9705 |
| diag | leaf + level 3 + leaf 10 nearest | 100 | 0.5335 / 0.8810 | 0.6635 / 0.9425 | 0.6335 / 0.9330 | 0.7500 / 0.9690 |
| diag | catalog, 10 nearest | 100 | 0.5260 / 0.8750 | 0.6645 / 0.9410 | 0.6300 / 0.9325 | 0.7475 / 0.9705 |
| diag | none + train queries | 10 | 0.5205 / 0.8590 | 0.6630 / 0.9385 | 0.6115 / 0.9170 | 0.7470 / 0.9705 |
| diag | leaf + level 3 + leaf 10 nearest + train queries | 10 | 0.5230 / 0.8655 | 0.6620 / 0.9400 | 0.6180 / 0.9205 | 0.7475 / 0.9705 |

- Not passed. Best hybrid R@100 over all rows and steps 0.9425 (+0.45 [-0.05, +1.00]), and among the non-train items it is 0.9690 (-0.15): no setting moves the candidate list.
- Longer training of "sage" raises dense recall without any graph (MLP at 50 steps: dense 0.5535 / 0.8780) while the hybrid falls (0.6530 / 0.9330; 100 steps 0.6460 / 0.9305). The graph rows follow the MLP: against the MLP at the same step, non-train only, hybrid R@100 -0.05 to +0.25, dense R@10 -0.70 to +0.50.
- "diag" with the graph helps the dense retriever alone: at 100 steps dense R@100 0.8810 against 0.8650 without graph (base 0.8555), dense R@10 non-train only +0.95 [+0.15, +1.80] against no graph. The hybrid does not move (non-train only R@100 0.9690 against 0.9700). The category-free 10 nearest items give about the same (dense R@100 0.8750, hybrid 0.9410).
- Adding the 18,000 train queries changes nothing (they are in-sample for the frozen encoder).
- First run (lr 1e-3, 50 / 100 / 200 steps, `outputs/ab/logs/pinsage_category_probe_lr1e-3.log`), stopped after the control: the layer without any graph went to dense R@10 0.5125 / 0.3360 / 0.1650 and hybrid R@10 0.6360 / 0.5595 / 0.4755. With 1,600 answers and every other item as a negative, a free item-side layer learns which items are answers. The smaller step and the "diag" layer were added for the second run.
- Not done: the encoder and the graph layer trained together from the start (4,000-query pilot scale, about 1 h on the laptop). GPU 74-79 C when checked.

## Cross-encoder + self-attention over the candidates (a GAT on the complete candidate graph), pilot, 2026-12-14 12:03-14:11, laptop RTX 4060

- Question (user, 2026-12-14): a GNN joined to the cross-encoder as one model, trained together. `src/probes/rerank_listattn.py` is a copy of `src/rerank.py` with `--list_layers N` (0 = the same model). The [CLS] vector of every (review chunk, item) pair is projected to 256 dimensions; 2 pre-norm Transformer encoder layers (4 heads) let the candidates of one query attend to each other; a linear output, zero at the start, is added to the pair's logit before the logsumexp over chunks. BERT and the layer are trained together with the same listwise loss (layer lr 1e-4, BERT 2e-5).
- Runner `src/probes/listattn_local.sh`; all other settings are those of the baseline pilot `tta_shuf` pass 0: train first 4,000 queries, 2 epochs, 1 gold + 7 negatives from the hybrid top-30, review chunks <= 320 tokens, val top-30 of `hybrid_c510`. Lists have 8 candidates in training and 30 at inference.
- Pass mark, set before the run: CE + hybrid >= 0.7115 (+1.0 on the baseline; run-to-run noise at this size is about 1 point).
- Run time 2 h 8 min instead of about 55 min: from 12:20 to 13:57 the GPU drew about 19 W instead of 42 W (battery at 10 %, charger delivering 3.8 W when checked) and a step took 4.8 s instead of 1.5 s. Speed only; the final loss is in line with the baseline (ep 2 step 1000: 1.3017 against 1.3427).

val R@10 (R@1), n = 2,000, `python src/probes/listattn_compare.py listattn2`; differences with a paired bootstrap (5,000 resamples, seed 42):

| scores | CE alone | CE + 0.5 z(hybrid) | CE + 1.0 z(hybrid) |
|---|---|---|---|
| baseline CE (`tta_shuf` pass 0) | 0.6670 (0.3250) | 0.7005 (0.3605) | 0.7015 (0.3640) |
| CE + list layer, trained together | 0.6670 (0.3215) | 0.6985 (0.3620) | 0.6985 (0.3740) |
| the same model without the layer's term | 0.6605 (0.3150) | 0.6955 (0.3640) | 0.7010 (0.3625) |

| difference in R@10 | CE alone | CE + hybrid (w = 1) |
|---|---|---|
| with layer - baseline | +0.00 [-1.15, +1.15] | -0.30 [-1.25, +0.65] |
| without term - baseline | -0.65 [-1.85, +0.55] | -0.05 [-0.90, +0.85] |
| with layer - without term | +0.65 [+0.05, +1.25] | -0.25 [-0.80, +0.30] |
| R@1, with layer - baseline | -0.35 [-1.65, +0.95] | +1.00 [-0.05, +2.05] |

- Not passed: CE + hybrid 0.6985 against the mark 0.7115, and against the baseline -0.30 (inside noise). Best weight each: 0.7015 (w = 1) against 0.6985 (w = 0.5). Ensemble z(baseline) + z(with layer), w = 1: 0.7055, the size of a two-seed average.
- What the layer does (`python src/probes/listattn_listsize.py listattn2`, the saved layer re-applied to the saved pair vectors on CPU):
  - It uses the other candidates. The pooled term varies inside a query with std 0.50 when the 30 candidates are in one list and 0.06 when every candidate is alone (the base score: 0.65).
  - The term follows the model's own score: correlation with the base score inside a query 0.87; at the gold item it is 1.23 above the query mean. The layer sharpens the ranking the pair scores already give and reorders little: with layer - without term, CE + hybrid R@10 -0.25 [-0.80, +0.30].
  - The term is large for every candidate (mean -1.19, |term| 1.32 against a logit std of 1.02): a shift shared by a list that does not change the order.
  - The list size is not the cause. CE alone / CE + hybrid R@10: one list of 30 0.6670 / 0.6985; every candidate alone 0.6585 / 0.6990; lists of 8 by hybrid rank 0.6530 / 0.6995, at random 0.6615 / 0.7020; lists of 15 by rank 0.6585 / 0.6970, at random 0.6705 / 0.7000. All within +-0.35 of each other on CE + hybrid.
- Files: `outputs/ab/logs/listattn2.log`, `runner_listattn.log`, `gpu_temp_listattn.log`; `outputs/ab/cands/listattn2_val_scores.npz`, `_val_base.npy`, `_val_pairs.npz`, `_list.pt` (not in Git).

Ensemble with the baseline cross-encoder (user question, 2026-12-14 15:48; `python src/probes/listattn_ensemble.py`): z(a) + z(b) per query, then + 1.0 z(hybrid). Controls of the same pilot size: the list-layer model without its term, the baseline on a second review order (no second model), the domain-pretrained pilot `dapt_ce` and the bert-large pilot `large_hn3f_shuf2`. Differences to the baseline alone (0.7015).

| ensemble | CE alone R@10 | CE + hybrid R@10 (R@1) | difference |
|---|---|---|---|
| baseline alone | 0.6670 | 0.7015 (0.3640) | |
| + list-layer model | 0.6735 | 0.7055 (0.3710) | +0.40 [-0.25, +1.10] |
| + the same model without the layer's term | 0.6660 | 0.7075 (0.3670) | +0.60 [-0.10, +1.30] |
| + baseline on a second review order | 0.6645 | 0.7055 (0.3640) | +0.40 [-0.20, +1.00] |
| + `dapt_ce` | 0.6905 | 0.7110 (0.3820) | +0.95 [+0.10, +1.80] |
| + bert-large | 0.6895 | 0.7090 (0.3755) | +0.75 [-0.05, +1.60] |
| + `dapt_ce` + list-layer model | 0.6925 | 0.7105 (0.3815) | +0.90 [+0.10, +1.70] |
| + `dapt_ce` + bert-large | 0.6975 | 0.7155 (0.3845) | +1.40 [+0.50, +2.30] |

- The ensemble with the list-layer model gives +0.40, inside noise, and the same as a second review order of the baseline itself (+0.40) or the list-layer model with its term removed (+0.60). The layer's part: [with term] - [without term] -0.20 [-0.60, +0.20]; added to baseline + `dapt_ce`: -0.05 [-0.60, +0.50].
- As a second model it is weaker than `dapt_ce`: [baseline + list layer] - [baseline + `dapt_ce`] R@10 -0.55 [-1.35, +0.25], R@1 -1.10 [-2.10, -0.10].

## MS MARCO reranker checkpoints as the cross-encoder start, pilot, 2026-12-14 20:08-21:23, laptop RTX 4060 (`src/probes/reranker_local.sh`)

- Question (user, D41): after the TA's oral answer that MS MARCO is allowed, does a cross-encoder that starts from an MS MARCO reranker beat or complement the bert-base cross-encoder?
- Checkpoints (model cards read 2026-12-14): `cross-encoder/ms-marco-MiniLM-L12-v2` (card: "trained on the MS Marco Passage Ranking task", training data `sentence-transformers/msmarco`; base `microsoft/MiniLM-L12-H384-uncased`, 33M parameters, distilled from an in-house UniLM v2) and `cross-encoder/ms-marco-electra-base` (same sentence; base `google/electra-base-discriminator`, ELECTRA paper arXiv 2003.10555 section 3.1: Wikipedia + BooksCorpus, replaced token detection). Neither card names Amazon data. Pilot only; not used in any submission.
- Setup: `src/rerank.py` unchanged, `--init <checkpoint>` (the trained scoring head is kept), otherwise the baseline pilot `tta_shuf` pass 0: first 4,000 train queries, 2 epochs, 1 gold + 7 negatives, review chunks <= 320 tokens, val top-30 of `hybrid_c510` (R@30 0.8190). Pass mark set before the run: CE + hybrid >= 0.7115 alone, or the ensemble with the baseline >= +1.0.
- Run time: MiniLM 22 min 39 s, electra-base 52 min 21 s (GPU 65-72 W, max 78 C; no slowdown). Training loss at the end of epoch 2: baseline 1.31-1.34, electra-base 1.29-1.35, MiniLM 1.55.

Single models, val n=2,000 (`python src/probes/reranker_compare.py`; paired bootstrap, 5,000 resamples, differences to the baseline in points):

| model (pilot) | CE alone R@10 (R@1) | + 0.5 z(hybrid) | + 1.0 z(hybrid) R@10 (R@1) | CE alone vs baseline | CE + hybrid (w=1) vs baseline |
|---|---|---|---|---|---|
| baseline bert-base (`tta_shuf`) | 0.6670 (0.3250) | 0.7005 | 0.7015 (0.3640) | | |
| `rr_minilm` (MS MARCO MiniLM-L12-v2) | 0.6435 (0.2830) | 0.6850 | 0.6955 (0.3520) | -2.35 [-4.00, -0.70] | -0.60 [-1.75, +0.55] |
| `rr_electra` (MS MARCO electra-base) | 0.6805 (0.3050) | 0.7005 | 0.7070 (0.3710) | +1.35 [-0.25, +2.85] | +0.55 [-0.60, +1.70] |
| control: `dapt_ce` | 0.6880 (0.3635) | 0.7110 | 0.7130 (0.3825) | | |
| control: bert-large | 0.6890 (0.3415) | 0.7100 | 0.7105 (0.3705) | | |

Ensembles (z(a) + z(b) per query, then + 1.0 z(hybrid)); difference to the baseline alone (0.7015):

| ensemble | CE alone R@10 | CE + hybrid R@10 (R@1) | difference |
|---|---|---|---|
| baseline + `rr_minilm` | 0.6850 | 0.7065 (0.3625) | +0.50 [-0.35, +1.35] |
| baseline + `rr_electra` | 0.6930 | 0.7100 (0.3820) | +0.85 [-0.05, +1.70] |
| baseline + second review order (control) | 0.6645 | 0.7055 (0.3640) | +0.40 [-0.20, +1.00] |
| baseline + `dapt_ce` (control) | 0.6905 | 0.7110 (0.3820) | +0.95 [+0.10, +1.80] |
| baseline + bert-large (control) | 0.6895 | 0.7090 (0.3755) | +0.75 [-0.05, +1.60] |
| baseline + `dapt_ce` + `rr_minilm` | 0.6980 | 0.7140 (0.3755) | +1.25 [+0.40, +2.15] |
| baseline + `dapt_ce` + `rr_electra` | 0.7020 | 0.7105 (0.3875) | +0.90 [-0.05, +1.85] |
| baseline + `dapt_ce` + bert-large (control) | 0.6975 | 0.7155 (0.3845) | +1.40 [+0.50, +2.30] |
| baseline + `rr_minilm` + `rr_electra` | 0.6910 | 0.7100 (0.3715) | +0.85 [-0.05, +1.75] |
| baseline + `dapt_ce` + bert-large + `rr_electra` | 0.7070 | 0.7085 (0.3890) | +0.70 [-0.20, +1.65] |
| baseline + `dapt_ce` + bert-large + `rr_minilm` | 0.7005 | 0.7145 (0.3805) | +1.30 |

- Not passed. `rr_electra` alone reaches 0.7070 (mark 0.7115) and its ensemble with the baseline +0.85 (mark +1.0, interval includes 0). `rr_minilm` is below the baseline alone.
- As an ensemble partner the new models are not better than the controls of the same pilot size (w=1): [baseline + `rr_electra`] - [baseline + `dapt_ce`] -0.10 [-1.00, +0.80], - [baseline + bert-large] +0.10 [-0.70, +0.90]; [baseline + `rr_minilm`] - [baseline + `dapt_ce`] -0.45 [-1.35, +0.45].
- On top of the three-model control: [+ `rr_electra`] - [baseline + `dapt_ce` + bert-large] -0.70 [-1.30, -0.15]; [+ `rr_minilm`] -0.10 [-0.75, +0.55]. Replacing the baseline by `rr_electra` in that ensemble: -0.25 [-0.90, +0.40].
- The gain of `rr_electra` exists only before the hybrid score is added: CE alone +1.35 as a single model and +0.95 [+0.20, +1.70] on top of the three-model control, but with + 1.0 z(hybrid) every ensemble in the table above lands in 0.7065-0.7155.
- The new models do differ from the baseline: the same rank-1 item as the baseline in 0.376 (`rr_minilm`) and 0.401 (`rr_electra`) of the queries, against 0.535 (`dapt_ce`), 0.464 (bert-large) and 0.726 (second review order).
- Not separated: `rr_electra` differs from the baseline in both the pre-training (ELECTRA) and the MS MARCO training; no plain `google/electra-base-discriminator` control was run.
- Files: `outputs/ab/logs/rr_minilm.log`, `rr_electra.log`, `runner_reranker.log`, `gpu_temp_reranker.log`; `outputs/ab/cands/rr_minilm_val_scores.npz`, `rr_electra_val_scores.npz` (not in Git).

## Bi-encoder started from `intfloat/e5-base` (v1), pilot, 2026-12-14 22:17-23:03, laptop RTX 4060 (`src/probes/bi_e5_local.sh`)

- Question (user, D41): is e5-base (v1) a better start for the bi-encoder than bert-base-uncased? Only e5-base-v2 (banned, discarded) had been tried before.
- Checkpoint: `intfloat/e5-base` (revision b533fe46). Card: "Training Details: please refer to our paper" = E5 paper arXiv 2212.03533: start bert-base-uncased; contrastive pre-training on CCPairs (Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, SimpleWiki, GooAQ, WikiHow, Yahoo Answers); fine-tuning on MS MARCO passage ranking, NQ, NLI. No Amazon training source is named. Status: the TA said in person (2026-12-14, relayed by the user) that MS MARCO inside the E5 list is fine; not yet confirmed in writing for this checkpoint. Pilot only; not used in any submission.
- Setup: `src/finetune.py` unchanged, run through `src/probes/bi_scores_finetune.py` (the same code plus the saved val score matrix). Budget of the pilot `bi_chunks_c510`: first 4,000 train queries, 3 epochs, batch 32, listwise loss with in-batch + 3 BM25 hard negatives (the same cached negatives), review chunks <= 510 tokens, item text 256 tokens, lr 2e-5. e5 gets its "query: " / "passage: " prefixes. Pass mark set before the run: hybrid R@100 >= 0.9260 (+1.0 over 0.9160) for BM25 + e5 or for BM25 + BERT + e5.
- Run time: e5 22 min 2 s, BERT again 22 min 3 s, zero-shot 2 min 16 s. Training loss at the end of epochs 1 / 2 / 3: e5 0.93 / 0.67 / 0.54; BERT ends at 0.72.

Val n=2,000, full ranking of the 50,000 items (`python src/probes/bi_e5_compare.py`; hybrid = 0.3 z(bm25) + 0.7 z(dense), the pipeline's setting, also the best a for both models):

| run | dense R@1 / R@10 / R@30 / R@100 | hybrid R@1 / R@10 / R@30 / R@100 |
|---|---|---|
| BM25 alone | | 0.1985 / 0.4845 / 0.6715 / 0.8415 |
| `dense_e5v1_concat`: e5-base zero-shot (5 reviews joined, 256 tokens, `src/dense.py`) | 0.1530 / 0.3970 / - / - | |
| `bi_chunks_c510` (bert-base-uncased, 2026-12-11) | - / 0.4255 / - / 0.8140 | - / 0.6145 / - / 0.9160 |
| `bi_bert_c510_sc` (the same run again) | 0.1575 / 0.4230 / 0.6120 / 0.8120 | 0.2655 / 0.6155 / 0.7875 / 0.9155 |
| `bi_e5v1_c510` (intfloat/e5-base) | 0.2890 / 0.5765 / 0.7455 / 0.8985 | 0.3310 / 0.6710 / 0.8330 / 0.9320 |
| BM25 + 0.5 e5 + 0.5 BERT (a=0.3) | 0.2825 / 0.5765 / 0.7465 / 0.9005 (dense part alone) | 0.3245 / 0.6675 / 0.8275 / 0.9335 |
| BM25 + 0.75 e5 + 0.25 BERT (a=0.3) | 0.2985 / 0.5815 / 0.7570 / 0.9060 (dense part alone) | 0.3305 / 0.6750 / 0.8405 / 0.9340 |
| for scale: full-train BERT `ft_bert_c510` (18,000 queries, best of 4 epochs, AWS) | - / 0.5325 / - / 0.8755 | - / 0.6640 / 0.8190 / 0.9355 |

| difference e5 - BERT (same budget, points) | R@10 | R@30 | R@100 |
|---|---|---|---|
| dense alone | +15.35 [+13.15, +17.50] | +13.35 [+11.20, +15.45] | +8.65 [+7.10, +10.25] |
| hybrid a=0.3 | +5.55 [+3.95, +7.15] | +4.55 [+3.20, +5.95] | +1.65 [+0.70, +2.60] |
| BM25 + 0.5 e5 + 0.5 BERT against BM25 + BERT | +5.20 [+3.90, +6.50] | +4.00 [+2.95, +5.10] | +1.80 [+1.05, +2.55] |

- Passed: BM25 + e5 hybrid R@100 0.9320 (mark 0.9260), the interval excludes 0 at every depth.
- The second run of the BERT pilot reproduces the first within 0.25 points (0.4230 / 0.8120 against 0.4255 / 0.8140; hybrid 0.6155 / 0.9155 against 0.6145 / 0.9160): the run-to-run noise is far below the e5 gain.
- With 4,000 training queries e5 already matches the BERT bi-encoder trained on all 18,000 in the hybrid (R@10 0.6710 against 0.6640, R@30 0.8330 against 0.8190, R@100 0.9320 against 0.9355) and is above it as a dense retriever alone (0.5765 / 0.8985 against 0.5325 / 0.8755). Different budgets, so this is a scale, not a comparison.
- Adding the BERT bi-encoder to BM25 + e5 changes little: R@100 0.9320 -> 0.9335-0.9345, R@10 0.6710 -> 0.6675-0.6750 over the grid (best cells chosen on this val). Misses at 100 (a=0.3): BM25 + BERT 169, BM25 + e5 136, both 105, only BERT 64, only e5 31; the three-signal fusion still misses 133.
- The gain holds for every query length (hybrid R@100 / R@10, BERT -> e5): 74-226 words 0.8855 / 0.5693 -> 0.9081 / 0.6145; 226-388 words 0.9193 / 0.6143 -> 0.9357 / 0.6577; 388+ words 0.9415 / 0.6627 -> 0.9520 / 0.7406.
- Zero-shot e5-base (0.3970) is below tuned BM25 (0.4845) and far above zero-shot BERT (0.0200); fine-tuning on 4,000 queries adds +18 points.
- Not measured here: the full-train e5 bi-encoder, and how much of the candidate gain survives the cross-encoder (the gain is largest at R@10 and R@30, where the cross-encoder already reorders).
- Files: `outputs/bi/logs/bi_e5v1_c510.log`, `bi_bert_c510_sc.log`, `dense_e5v1_concat.log`, `runner_e5.log`, `gpu_temp_e5.log`; `outputs/bi/cache/bi_e5v1_c510_val_dense.npy`, `bi_bert_c510_sc_val_dense.npy` (400 MB each, not in Git).

## Review-to-review encoder started from `intfloat/e5-base` (`rm_e5`), full training, 2026-12-14 23:41 - 2026-12-15 00:37, laptop RTX 4060 (`src/probes/review_match_local.sh rm_e5`)

Same recipe and data as `rm_base` (18,000 train-split items, 3 epochs, chunks <= 382 tokens, batch 32, lr 2e-5, `--grad_ckpt`); only the start model differs. Both review sets get e5's "query: " prefix. Training 2,524 s, peak 4.17 GB.

| held-out, part A finds part B among 2,000 items | before training | ep 1 | ep 2 | ep 3 |
|---|---|---|---|---|
| `rm_base` R@1 | 0.068 | 0.3675 | 0.3793 | 0.3933 |
| `rm_e5` R@1 | 0.3383 | 0.4685 | 0.4923 | 0.4938 |
| `rm_e5` R@10 | 0.6573 | 0.8005 | 0.8098 | 0.8123 |

Label-free check of `review_dense_probe.py` (share of queries whose best review match among the train items is the rank-1 item of the model without a review term; val = chance level because no val answer is in the memory; test - val = real matches found):

| scores | signal | val | test | gap, rank 1 | gap, in top-10 |
|---|---|---|---|---|---|
| `final_teacher` | review BM25 | 0.0310 | 0.1270 | +0.0960 | +0.1310 |
| `final_teacher` | `rm_base` | 0.0290 | 0.1245 | +0.0955 | +0.1221 |
| `final_teacher` | `rm_e5` | 0.0375 | 0.1529 | +0.1154 | +0.1262 |
| `final_ce` | review BM25 | 0.0230 | 0.1286 | +0.1056 | +0.1310 |
| `final_ce` | `rm_base` | 0.0245 | 0.1257 | +0.1012 | +0.1294 |
| `final_ce` | `rm_e5` | 0.0335 | 0.1534 | +0.1199 | +0.1346 |

- `rm_e5` finds more matches than `rm_base` at rank 1 (+2.0 / +1.9 points of the gap) and is the first review-to-review signal above review BM25 on this check.
- The best rule (`m5a` settings) with `rm_e5` in place of `rm_base`, on the same `final_ce` scores: val R@10 0.8365 (`rm_base` 0.8370; val has no memory-side answer, so it cannot show the difference), test rank-1 is a train item 0.615 (0.613). Against the submitted `m5a` file: same rank-1 item for 94.1% of the test queries, 9.61 of 10 items shared on average. File `outputs/rm/subs/2021190616_m5a_rme5.csv`, made by the `final_fuse.py` call of the next section with `--dense outputs/rm/emb_rm_e5.npz`. Submitted 2026-12-15 00:49 KST as `m5a_rme5`: Kaggle public 0.87048 (`m5a` 0.86927, +0.12 points; about 6% of the rank-1 items differ, so the difference is small against the noise of the public half).
- Files: `outputs/rm/logs/rm_e5.log`, `rm_e5_probe_teacher.log`, `rm_e5_probe_final.log`, `runner_rm_e5.log`; `outputs/rm/ckpt/rm_e5`, `outputs/rm/emb_rm_e5.npz` (not in Git).

## The best submission through the reproducible path, check, 2026-12-14 23:52 - 2026-12-15 00:44

`m5a` (Kaggle 0.86927) was made with `src/probes/fuse_grid.py`. Its settings are now arguments of `src/final_fuse.py` (`--zd_w`, `--dense`), and the review-to-review encoder is the step `rm` of `run_final.sh` (`src/review_match.py --emb` / `--encode_only`).

| check | result |
|---|---|
| `python src/final_fuse.py --scores final_ce --tag best --time_model mix --help_w 0.5 --len_w 0.5 --ver_w 0.5 --cat_w 1.0 --gate mass --outside 5 --zd_w 1.0 --dense outputs/rm/emb_rm_base.npz --hub 2:0.5 --primary 2:0.5` against the submitted `2021190616_m5a.csv` | identical file (`cmp`), val R@10 0.8370 |
| `python src/review_match.py --name rm_base --encode_only --emb <file>` on the checkpoint `outputs/rm/ckpt/rm_base` against `outputs/rm/emb_rm_base.npz` (written by `review_dense_probe.py` on 2026-12-12) | all six arrays byte-identical (same laptop GPU; 376 s) |
| tiny run (16 items, CPU, BERT and e5 start): vectors written right after training against `--encode_only` from the saved checkpoint | max difference 0.0; `retriever.json` records the prefix (`e5` / `none`) and `--encode_only` follows it |

`run_final.sh` (default path) now prints, for the steps `rm fuse`, the `review_match.py` command of `rm_base` and the `final_fuse.py` call above with `--dense outputs/cands/rm_base_emb.npz` -> `2021190616_best.csv`.

## New pipeline on AWS (e5 bi-encoder, DAPT cross-encoder), first server, 2026-12-15 01:19 - (stopped before the final cross-encoder was saved)

Command (cell `aws_final_cell.py`, code at `e89fc2a`, L4 24 GB, torch 2.10.0+cu128, transformers 5.20.2): `RETRIEVER=e5 CE_INIT=dapt REVIEW_ENC=e5 TEACHER_DEPTHS=30 DEPTHS="30 50 100" bash run_final.sh data 2021190616 <step>`, one step per call. Times are KST (server clock UTC + 9 h).

| step | name | time | val result | same step of the BERT path |
|---|---|---|---|---|
| `dapt` | `dapt_bert` | skipped (made on the laptop, `state_dapt_bert.zip`) | | |
| `bi` | `ft_e5_c510` | 01:19 - 03:01 (1 h 41 min) | dense only R@10 0.6370, R@30 0.7905, R@50 0.8530, R@100 0.9140 (best epoch 3, early stop after 5) | `ft_bert_c510` R@10 0.5325, R@100 0.8755 |
| `hyb` | `hybrid_e5` | 03:01 - 03:08 | alpha 0.3: R@1 0.3590, R@10 0.7085, R@30 0.8505, R@50 0.8995, R@100 0.9530 | `hybrid_c510` 0.6640 / 0.8190 / 0.8725 / 0.9355 (R@10 / 30 / 50 / 100) |
| `teacher` | `final_teacher_e5_dapt` | 03:08 - 07:47 (4 h 39 min; test scoring at depth 30 about 78 min) | depth 30 per epoch (CE only / CE + hybrid): 0.7290 / 0.7360, 0.7135 / 0.7400; final depth 30: w 0 0.7270, w 0.5 0.7405, w 1.0 **0.7415** (R@1 0.4180), w 2 0.7325 | `final_teacher` depth 30 per epoch 0.7170 / 0.7150 / 0.7160, chosen depth 100 0.7260 |
| `pseudo` | | 07:47 | margin >= 3.0, val precision 90.2%, 4,118 labels (368 val + 3,750 test, about 366 wrong expected) | 3,821 labels |
| `final` | `final_ce_e5_dapt` | started 07:47; at 09:00 epoch 1 step 5,400 of 5,530 (about 74 min per epoch) | not received | |

- The step `final` did not deliver its state zip. The last zip the browser received is `state_e5_dapt_after_pseudo.zip` (07:48). In the evening the account of the first server answered "access denied" (reported by the user, 2026-12-15 about 21:00); the cause is not confirmed (budget used up is the likely one). The checkpoint of `final_ce_e5_dapt` is only on that server.
- The four zips were downloaded a second time at 13:21 - 13:23 (`... (1).zip`); the copies are identical to the first ones (sha256).
- Interim check on the laptop (2026-12-15 21:08, scratch folder, nothing submitted): the best rule on the **teacher** scores of the new pipeline, `python src/final_fuse.py --scores final_teacher_e5_dapt --tag tbest_e5_dapt --time_model mix --help_w 0.5 --len_w 0.5 --ver_w 0.5 --cat_w 1.0 --gate mass --outside 5 --zd_w 1.0 --dense outputs/rm/emb_rm_e5.npz --hub 2:0.5 --primary 2:0.5`:

| scores | depth | val R@10, no hubness | val R@10, tau 2 lam 0.5 | test rank-1 is a train item |
|---|---|---|---|---|
| `final_ce` (old pipeline, `m5a_rme5`, Kaggle 0.87048) | 100 | 0.7900 | 0.8365 | 0.615 |
| `final_teacher_e5_dapt` (new pipeline, teacher only) | 30 | 0.8040 | 0.8115 | 0.560 |

- Before the hubness step the new teacher at depth 30 is 1.4 points above the old final cross-encoder at depth 100. After it, it is 2.5 points below: the hubness step adds 0.75 points at depth 30 and 4.65 points at depth 100. Not verified why; the candidate list of 30 holds the answer for 0.8505 of the val queries (0.9530 at depth 100), so a shorter list leaves less to reorder (hypothesis). The teacher-only file is therefore not a submission candidate; the final cross-encoder scored at depth 100 is still needed.

## New pipeline on AWS, second server: final cross-encoder, review encoder, fuse, 2026-12-15 21:38 - 2026-12-16 06:58

Same cell and command as the section above, code at `e89fc2a`, second server (L4). `state_dapt_bert.zip` and `state_e5_dapt_after_pseudo.zip` were uploaded; the steps `dapt bi hyb teacher pseudo` were skipped and `final` started from scratch at 21:38. The browser tab was reloaded during the run, so the zips were fetched by hand the next morning (`state_e5_dapt_after_fuse.zip`, `state_e5_dapt_full.zip`).

| step | name | time (KST) | val result | same step of the BERT path |
|---|---|---|---|---|
| `final` | `final_ce_e5_dapt` | 21:38 - 06:21 (8 h 43 min: 3 epochs of 5,530 steps, about 72 min each; val scoring at depth 100 1,534 s; test scoring at depth 100 15,456 s) | 22,118 training queries (18,000 + 4,118 pseudo labels); depth 30 per epoch (CE only / CE + hybrid): 0.7270 / 0.7395, 0.7290 / 0.7415; after epoch 3, best w per depth: depth 30 0.7490, depth 50 0.7515, depth 100 **0.7540** (w 1.0, R@1 0.4245; CE only 0.6955) -> chosen depth 100, w 1.0 | `final_ce` depth 30 per epoch 0.7110 / 0.7150; chosen depth 100 0.7345 |
| `rm` | `rm_e5` | 06:21 - 06:53 (1,893 s; peak 4.17 GB) | held-out R@1 before / ep 1 / ep 2 / ep 3: 0.3385 / 0.4658 / 0.4923 / 0.4958 (R@10 0.8085) | laptop run of `rm_e5`: 0.3383 / 0.4685 / 0.4923 / 0.4938 |
| `fuse` | four versions | 06:54 - 06:58 | table below | |

Versions written by the step `fuse` (val R@10; "train item" = share of test queries whose rank-1 item is a train item):

| file `2021190616_<tag>.csv` | scores | settings | val R@10, no hubness | val R@10, primary | train item | Kaggle public |
|---|---|---|---|---|---|---|
| `clean_e5_dapt` | teacher, depth 30 | two-case rule (review BM25 0.5, time 0.5), no hubness | 0.7625 | 0.7625 | 0.798 | 0.81820 |
| `teacher_e5_dapt` | teacher, depth 30 | + hubness tau 2 lam 0.5 (tau 4: 0.7920) | 0.7625 | 0.7720 | 0.735 | 0.82405 |
| `final_e5_dapt` | final CE, depth 100 | same (tau 4: 0.8125) | 0.7655 | 0.7855 | 0.762 | 0.85597 |
| `best_e5_dapt` | final CE, depth 100 | `m5a` settings (`BEST` of `run_final.sh`) with `rm_e5` | 0.8215 | **0.8630** | 0.598 | **0.88588** (2026-12-16 11:03, message `best_e5_dapt`) |
| for comparison: `m5a_rme5` (old pipeline: `hybrid_c510`, `final_ce`, same settings) | final CE, depth 100 | | 0.7900 | 0.8365 | 0.615 | 0.87048 |

- `best_e5_dapt` against `m5a_rme5`: val R@10 +2.65 points, Kaggle public +1.54 points. Same rank-1 item for 78.4% of the test queries, 7.07 of 10 items shared on average.
- The file was made by the unchanged pipeline script on the server (no manual step after `run_final.sh`). Format check before the submission: 19,858 rows in the order of `test_queries.json`, 10 distinct catalog ids per row.
- Which of the three changes (e5 bi-encoder, DAPT cross-encoder start, teacher depth 30) gives how much is not separated by this run.

Kaggle public scores of the stages of this run (ablation, submitted 2026-12-16 11:06, user request "ablation 용으로 제출 몇번 해보자"; message = file tag):

| file `2021190616_<tag>.csv` | what it is | val R@10 | Kaggle public |
|---|---|---|---|
| `hybrid_e5` | BM25 + e5 bi-encoder, no cross-encoder | 0.7085 | 0.73743 |
| `final_ce_e5_dapt` | + final cross-encoder (depth 100, CE + 1.0 z(hybrid)), no train-review rule | 0.7540 | 0.78859 |
| `clean_e5_dapt` | teacher cross-encoder + two-case rule (review BM25, time), no pseudo labels, no hubness | 0.7625 | 0.81820 |
| `teacher_e5_dapt` | + hubness reduction (tau 2, lam 0.5) | 0.7720 | 0.82405 |
| `final_e5_dapt` | final cross-encoder (pseudo labels) + two-case rule + hubness | 0.7855 | 0.85597 |
| `best_e5_dapt_nohub` | best settings without hubness reduction | 0.8215 | 0.87259 |
| `best_e5_dapt` | best settings | 0.8630 | **0.88588** |

- Same stages of the BERT pipeline (2026-12-12 / 13): clean 0.75727, best without hubness 0.85204 (`m9h`), best 0.86927 (`m5a`).
- Hubness reduction adds 1.33 points on the best settings (1.72 in the BERT pipeline).

## Variants of the best file of the new pipeline, 2026-12-16 11:09 - 11:31 (laptop CPU, user request: more submissions)

Base = `best_e5_dapt` (Kaggle 0.88588). Val = non-memory side; the column "val" is without hubness reduction (the one that can be trusted; see "Bias in val with hubness" above, F46), "val hub" with it (pool = val + test). All files written by `src/probes/fuse_grid.py` (keys `tau`, `lam`, `alt` added), `src/probes/ce_union_ensemble.py` and `src/probes/pipeline_ensemble.py`; logs `outputs/logs/fuse_grid_n_1216.log`, `pipeline_ensemble_1216.log`.

Check first: the base settings recomputed on the laptop (`n0`) differ from the file made on the server in 55 of 19,858 rows (14 rows with another set of ten ids, rank 1 identical everywhere; same val numbers). Cause not examined; floating-point differences between the two machines are the likely one.

Settings of the rule (one change each):

| file | change | val | val hub | same rank-1 as base | Kaggle public | vs base |
|---|---|---|---|---|---|---|
| `n0` (= base) | | 0.8215 | 0.8630 | | 0.88588 | |
| `n3` | review encoder weight 1.0 -> 1.5 | 0.8250 | 0.8650 | 96.0% | 0.88609 | +0.02 |
| `n4` | review encoder weight 2.0 | 0.8270 | 0.8700 | 93.7% | 0.88417 | -0.17 |
| `n13` | time weight 0.5 -> 0.75 | 0.8245 | 0.8670 | 93.5% | 0.88568 | -0.02 |
| `n7` | hubness lam 0.4 | 0.8215 | 0.8560 | 97.2% | 0.88488 | -0.10 |
| `n8` | hubness lam 0.6 | 0.8215 | 0.8680 | 96.5% | 0.88659 | +0.07 |
| `n10` | hubness tau 3 | 0.8215 | 0.8890 | 92.8% | 0.88417 | -0.17 |
| not submitted: `n5` review BM25 weight 0.25, `n6` outside 10, `n11` / `n12` catalog time prior 1.5 / 0.5 | | 0.8190 / 0.8215 / 0.8165 / 0.8135 | 0.8560 / 0.8625 / 0.8585 / 0.8610 | | | |

- No setting moves the score by more than 0.17 in either direction; the settings carried over from the BERT pipeline stay.

Other cross-encoders added to the final one without new scoring (`ce_union_ensemble.py`: per-query z-scores looked up at the new candidates, a candidate the other model did not score gets that model's lowest value; the old pipeline's scores cover 72% of the new candidates, 94% of the first 30):

| file | cross-encoder score | val, CE + hybrid only | val (full rule) | val hub | Kaggle public | vs base |
|---|---|---|---|---|---|---|
| base | `final_ce_e5_dapt` | 0.7540 | 0.8215 | 0.8630 | 0.88588 | |
| `n14` | + 0.25 old `final_ce` | 0.7580 | 0.8215 | 0.8650 | 0.88750 | +0.16 |
| `n1` | + 0.5 old `final_ce` | 0.7580 | 0.8210 | 0.8600 | 0.88800 | +0.21 |
| `n2` | + 0.5 old `final_ce` + 0.25 new teacher | 0.7600 | 0.8210 | 0.8580 | 0.88740 | +0.15 |
| not submitted | + 1.0 old `final_ce`; + 0.5 old teacher; + 0.5 old `final_ce` + 0.5 old teacher | 0.7520; 0.7530; 0.7490 | | | | |

Average of the two complete pipelines (`pipeline_ensemble.py`): each pipeline's final probabilities over its own candidates (best settings, gate), p = (1 - c) p_new + c p_old over the union of the two lists, then the same hubness reduction. Checks: c = 0 gives `n0` and c = 1 gives the submitted `m5a_rme5`, both byte for byte. The val gold is in the new list for 0.9530 of the queries, in the old 0.9355, in the union 0.9650.

| file | c (weight of the old pipeline) | val | val hub | Kaggle public | vs base |
|---|---|---|---|---|---|
| `p0` (= base) | 0 | 0.8215 | 0.8630 | 0.88588 | |
| `p15` | 0.15 | 0.8210 | 0.8650 | 0.88881 | +0.29 |
| `p25` | 0.25 | 0.8190 | 0.8640 | **0.88981** | +0.39 |
| `p35` | 0.35 | 0.8175 | 0.8625 | **0.88981** | +0.39 |
| `p30l6` | 0.3, hubness lam 0.6 | 0.8160 | 0.8660 | **0.88981** | +0.39 |
| `p50` | 0.5 | 0.8095 | 0.8615 | 0.88850 | +0.26 |
| `p100` (= `m5a_rme5`) | 1 | 0.7900 | 0.8365 | 0.87048 | -1.54 |

- The public score rises up to c = 0.25 - 0.35 and falls after; val (non-memory side) is flat up to 0.15 and falls after. Val cannot see the memory side, where the old pipeline may add more (not verified).
- The gain (+0.39) is about two to three times the spread of the single-setting variants above (-0.17 to +0.07); it was read off the public board with five tries of c, so it is optimistic.
- Cost: the file needs both pipelines (BERT path and e5 + DAPT path of `run_final.sh`) and this script as an extra step; `best_e5_dapt` needs one.

## Baselines without a neural model: BM25 + review timestamps (2026-12-16 13:15 - 13:20, CPU 5 min)

Question: every baseline so far uses the review text only. How much do the review timestamps add to the simplest text model?

- `python src/probes/bm25_time_baseline.py` writes the BM25 top-100 (k1=3, b=1, log query weights; val R@10 0.4845, R@100 0.8415) as `outputs/cands/bm25only_{val,test}_scores.npz` (ce = hyb = BM25 score, w = 0). Its top-10 file differs from the submitted `2021190616_bm25.csv` in 56 rows (11 sets): order of tied scores.
- `python src/final_fuse.py --scores bm25only --tag <tag> --time_model mix --hub 2:0.5 --primary none <options>`: the two-case rule of the final method on top of z(BM25), p = 0.5, no gate, temperature 1.0 (val). Log: `outputs/logs/bm25_time_baseline_1216.log`.

| tag | added to BM25 | options | val R@10, no hubness | val R@10, hubness tau 2 lam 0.5 (inflated, F46) | test rank-1 is a train item | Kaggle |
|---|---|---|---|---|---|---|
| `bm25` | nothing | | 0.4845 | | | 0.51586 |
| `bm25_time` | timestamp LLR on train items, weight 0.5 | `--zr_w 0 --time_w 0.5` | 0.4765 | 0.5650 | 0.842 | 0.63510 |
| `bm25_time1` | same, weight 1.0 | `--zr_w 0 --time_w 1.0` | 0.4975 | 0.6205 | 0.897 | 0.63188 |
| `bm25_time_cat` | + time predicted from the catalog text (ridge) for the other items | `--zr_w 0 --time_w 0.5 --cat_w 1.0` | 0.4990 | 0.5820 | 0.833 | 0.64779 |
| `bm25_rev_time_cat` | + BM25 against the train reviews of the item | `--zr_w 0.5 --time_w 0.5 --cat_w 1.0` | 0.5140 | 0.6105 | 0.887 | 0.66733 |

- Val holds no query whose answer is a train item, so the val column shows only what happens to the other queries: the timestamps do not hurt them (0.4765 - 0.4975), and the catalog time prior adds about +2.2 (0.4765 -> 0.4990). The gain on the queries whose answer is a train item can only be read on Kaggle.
- Rank 1 is a train item for 83-90% of the test queries (train items are 40% of the catalog): with a weak text score and a constant p = 0.5 the best time-compatible train item takes half of the probability. The top-10 still holds the other side's items; no gate is used in these baselines.
- Kaggle (2026-12-16 13:22 KST, files without hubness): the timestamps alone lift BM25 from 0.51586 to 0.63510 (+11.9 points), more than the fine-tuned bi-encoder alone (0.55071) and close to the BM25 + BERT hybrid (0.67982), without any training. Weight 0.5 vs 1.0: 0.63510 vs 0.63188, no reliable difference. The catalog time prior adds +1.27 (0.64779) and the review-to-review BM25 another +1.95 (0.66733).
- Reading: the gain sits on the queries whose answer is a train item, which val does not contain (val moved by -0.8 to +1.3 for the same files).

## Ablations for the report, new pipeline (2026-12-16 23:16 - 23:49, laptop CPU; every file scored on Kaggle)

All rows use the scores of the AWS run (`final_ce_e5_dapt`, `final_teacher_e5_dapt`, `hybrid_e5`, `rm_e5_emb.npz`); nothing was retrained. Commands: `python src/probes/fuse_grid.py <scores> outputs --dense outputs/cands/rm_e5_emb.npz --set <tag>:<keys>` (logs `outputs/logs/fuse_grid_ab_1216.log`, `fuse_grid_ab_teacher_1216.log`, `fuse_grid_ab_d30_1216.log`). Best settings = `zd=1,help=0.5,len=0.5,ver=0.5,cat=1,gate=mass,out=5` (zr 0.5, time 0.5 are the defaults), hubness tau 2, lam 0.5. Reference `ab_full` = the best settings recomputed on the laptop (byte-identical to `n0`, 55 rows differ from the server-made `best_e5_dapt`): Kaggle 0.88588, the same score as the server file.

Val columns: the non-memory side only (no val answer is a train-split item); the column with hubness is inflated (F46).

### Leave one part out of the final method

| tag | removed part (keys changed) | val R@10 no hubness | val R@10 hubness | test rank-1 is a train item | train items in the test top-10 | Kaggle | vs full |
|---|---|---|---|---|---|---|---|
| `ab_full` | nothing | 0.8215 | 0.8630 | 0.598 | 2.30 | **0.88588** | |
| `ab_notime` | timestamp LLR (`time=0`) | 0.8055 | 0.8365 | 0.591 | 2.84 | 0.85718 | -2.87 |
| `ab_nofields` | helpful votes, review length, verified purchase (`help, len, ver = 0`) | 0.8120 | 0.8375 | 0.601 | 2.62 | 0.87370 | -1.22 |
| `ab_nocat` | time predicted from the catalog text (`cat=0`) | 0.8025 | 0.8500 | 0.603 | 2.30 | 0.88246 | -0.34 |
| `ab_nometa` | all of the three above: no review field other than the text | 0.7800 | 0.8040 | 0.565 | 3.16 | 0.82395 | **-6.19** |
| `ab_nozd` | review-to-review bi-encoder (`zd=0`) | 0.8160 | 0.8515 | 0.591 | 2.55 | 0.88165 | -0.42 |
| `ab_nozr` | review-to-review BM25 (`zr=0`) | 0.8175 | 0.8505 | 0.595 | 2.56 | 0.88357 | -0.23 |
| `ab_notext` | both review-to-review text scores | 0.8010 | 0.8325 | 0.589 | 3.15 | 0.87813 | -0.78 |
| `ab_nogate` | per-query gate (constant p = 0.5) | 0.7900 | 0.8140 | 0.815 | 3.19 | 0.87793 | -0.80 |
| `ab_noout` | train items from outside the candidates (`out=0`) | 0.8245 | 0.8715 | 0.581 | 2.03 | 0.88357 | -0.23 |
| `best_e5_dapt_nohub` (server file) | hubness reduction | 0.8215 | | | | 0.87259 | -1.33 |
| `ab_final_d30` | candidates 31-100 (final cross-encoder scores cut to the hybrid top-30, w 1.0 picked on val) | 0.8040 | 0.8110 | 0.561 | 1.92 | 0.85436 | -3.15 |
| `ab_teacher` | pseudo labels and candidates 31-100 (teacher cross-encoder, scored at depth 30 only) | 0.8030 | 0.8090 | 0.561 | 1.89 | 0.85376 | -3.21 |

### Adding the parts one at a time (final cross-encoder, depth 100; hubness on from `cu1`)

| tag | method | val R@10 no hubness | val R@10 hubness | test rank-1 is a train item | Kaggle | step |
|---|---|---|---|---|---|---|
| `final_ce_e5_dapt` | cross-encoder + hybrid, no train review, no hubness | 0.7540 | | | 0.78859 | |
| `cu1` | + two-case rule with review-to-review BM25 (p 0.5) + hubness | 0.7455 | 0.7580 | 0.595 | 0.81136 | +2.28 |
| `cu2` | + timestamp LLR | 0.7660 | 0.7900 | 0.765 | 0.85758 | +4.62 |
| `cu3` | + helpful votes, review length, verified purchase | 0.7755 | 0.8030 | 0.808 | 0.86856 | +1.10 |
| `cu4` | + time predicted from the catalog text | 0.7840 | 0.8140 | 0.797 | 0.87400 | +0.54 |
| `cu5` | + review-to-review bi-encoder | 0.7905 | 0.8185 | 0.821 | 0.87481 | +0.08 |
| `ab_noout` | + per-query gate | 0.8245 | 0.8715 | 0.581 | 0.88357 | +0.88 |
| `ab_full` | + train items from outside the candidates | 0.8215 | 0.8630 | 0.598 | 0.88588 | +0.23 |

### Stages before the rule (first stage and reranking)

| file | method | val R@10 | Kaggle |
|---|---|---|---|
| `dense_bertft_in100` | fine-tuned BERT bi-encoder `ft_bert_c510` alone, ranked inside the `hybrid_c510` top-100 (exact dense search on val: 0.5325) | 0.5455 | 0.57750 |
| `hybrid_c510` | BM25 + `ft_bert_c510` (alpha 0.3) | 0.6640 | 0.67187 |
| `dense_e5ft_in100` | fine-tuned e5 bi-encoder `ft_e5_c510` alone, ranked inside the `hybrid_e5` top-100 (exact dense search on val: 0.6370) | 0.6410 | 0.68929 |
| `hybrid_e5` | BM25 + `ft_e5_c510` (alpha 0.3) | 0.7085 | 0.73743 |
| `final_teacher_e5_dapt_only` | teacher cross-encoder alone, depth 30 | 0.7270 | 0.75878 |
| `final_teacher_e5_dapt` | teacher cross-encoder + hybrid (w 1.0), depth 30 | 0.7415 | 0.77731 |
| `final_ce_e5_dapt_d30` | final cross-encoder (train + pseudo labels) + hybrid (w 1.0), depth 30 | 0.7490 | 0.78114 |
| `final_ce_e5_dapt_only` | final cross-encoder alone, depth 100 | 0.6955 | 0.73421 |
| `final_ce_e5_dapt` | final cross-encoder + hybrid (w 1.0), depth 100 | 0.7540 | 0.78859 |

The two `_in100` rows are not an exact dense search: the test queries were only scored inside the hybrid top-100 (the checkpoint would have to be run again for the exact list). On val the restriction adds +0.4 (e5) and +1.3 (BERT) to R@10, so these Kaggle numbers are slightly optimistic for "dense only". Check of the recipe: the first 10 columns of `hybrid_e5_test.npz` equal the submitted `hybrid_e5` file in every row, and the teacher rerank recomputed from the score file equals the server-made file in every row.

Reading:
- The review fields other than the text are the largest block of the final method: -6.19 when all are removed, -2.87 for the timestamps alone, -1.22 for helpful votes + length + verified purchase, -0.34 for the catalog time prior. In the cumulative order the timestamps add +4.62.
- **Pseudo labels vs depth (correction of an earlier reading).** At the same depth 30 the pseudo-labelled cross-encoder is +0.38 over the teacher as a reranker (0.77731 -> 0.78114) and +0.06 inside the full method (0.85376 -> 0.85436). Going from depth 30 to 100 with the same cross-encoder adds +0.75 as a reranker and **+3.15** inside the full method. So the +3.2 between `teacher_e5_dapt` (0.82405) and `final_e5_dapt` (0.85597) in the stage table above is the depth of the candidate list, not the pseudo labels. (The BERT path, where teacher and final were both scored at depth 100, gave +0.24 / +0.48 for the pseudo labels.)
- Depth matters far more with the review memory than without it (+3.15 vs +0.75): the memory evidence can lift a train item from rank 31-100, the cross-encoder alone rarely does (hypothesis; the split by rank of the lifted items was not computed).
- The cross-encoder alone at depth 100 (0.73421) is below the hybrid list it reranks (0.73743); with the hybrid score added it is +5.1 above. At depth 30 the cross-encoder alone is already above the hybrid (0.75878).
- e5 start vs BERT start of the bi-encoder: +11.2 dense (0.57750 -> 0.68929), +6.6 after mixing with BM25 (0.67187 -> 0.73743).
- The gate adds +0.80 / +0.88; without it rank 1 is a train item for 81.5% of the test queries (59.8% with it; train items are 40% of the catalog).
- The two review-to-review text scores overlap: -0.23 and -0.42 one at a time, -0.78 together; in the cumulative order the bi-encoder adds only +0.08 once the other evidence is in.
- Val (no hubness) has the same sign as Kaggle for every removed part except the outside items (val +0.30 without them, Kaggle -0.23): they can only help a query whose answer is a train item, which val does not hold.

### More baselines and one more removed part (2026-12-17 00:01 - 00:12; laptop, GPU 2 min for the zero-shot row)

| file | method | val R@10 (no hubness) | Kaggle |
|---|---|---|---|
| `dense_e5v1_zs` | `intfloat/e5-base` zero-shot, exact dense search (`src/dense.py --model intfloat/e5-base --query_mode concat --max_len 256`, 5 reviews joined; out dir `outputs/bi`) | 0.3970 | 0.41172 |
| `bm25_rule` | BM25 top-100 + the whole rule without any neural model (`fuse_grid.py bm25only ... help=0.5,len=0.5,ver=0.5,cat=1,gate=mass,out=5`, hubness tau 2 lam 0.5) | 0.5515 | 0.75244 |
| `bm25_rule_zd` | same + review-to-review bi-encoder (`zd=1`) | 0.5645 | 0.76855 |
| `ab_noce` | final method without the cross-encoder: best settings on the hybrid score alone (`hybrid_e5_noce_*_scores.npz`: ce = hyb, w = 0; temperature 0.7) | 0.7880 | 0.85980 (-2.61 vs full) |

Log `outputs/logs/fuse_grid_ab_noce_1217.log`, `outputs/bi/logs/dense_e5v1_zs.log`.

- Zero-shot e5-base (0.41172) is far above zero-shot BERT (0.02336) and below BM25 (0.51586); fine-tuning lifts it to 0.68929 (ranked inside the hybrid top-100).
- BM25 with the review-memory rule and no neural model reaches 0.75244: above the BM25 + e5 hybrid (0.73743) and close to the cross-encoder rerank without train reviews (0.78859). Ladder without a neural model: 0.51586 (BM25) -> 0.63510 (+ timestamps) -> 0.66733 (+ catalog time prior, review BM25) -> 0.75244 (+ helpful votes / length / verified, gate, outside items, hubness).
- The neural models (bi-encoder + cross-encoder) are worth 0.88588 - 0.75244 = +13.3 on top of the rule; the cross-encoder alone +2.61 (0.85980 -> 0.88588).
- An exact dense search with the fine-tuned e5 bi-encoder on the test queries cannot be run: the checkpoint `ft_e5_c510` (and `final_teacher_e5_dapt`) stayed on the first server (its account answers "access denied" since 2026-12-15, see above); none of the state zips holds it (`unzip -l`: checkpoints present are `dapt_bert`, `final_ce_e5_dapt`, `rm_e5`). The candidate files `hybrid_e5_{val,test,train}.npz` and the teacher scores are held. Update 2026-12-17 15:20: the bi-encoder was trained again on the laptop, see the next section.

## Reproduction check: e5 bi-encoder trained again on another GPU (2026-12-17 10:55 - 15:19, laptop RTX 4060 8 GB)

Why: the first bi-encoder checkpoint `ft_e5_c510` stayed on the first server. Question: when the bi-encoder is trained again from scratch with the submitted command, does the pipeline end at the same result?

- Runner `src/probes/bi_e5_retrain_local.sh`: the `bi` step of `run_final.sh` (RETRIEVER=e5; `finetune.py --model intfloat/e5-base --loss listwise --n_neg 3 --neg_source bm25 --epochs 8 --patience 2 --query_mode chunks --c_budget 510 --grad_ckpt --eval_hybrid --eval_bs 128`, seed 42) + `hybrid.py`, out dir `outputs/re` (nothing of the first run overwritten), without `--skip_test` so the exact dense test top-10 is written. Training 10:55 - 13:49 (2 h 54 min; L4: 1 h 41 min), candidates 13:49 - 14:04.
- Not bit-identical: bfloat16 autocast on a different GPU (loss at step 50: 3.1405 vs 3.1375 on the server). Same early stop (after epoch 5) and same best epoch (3); val R@10 per epoch 0.6170 / 0.6370 / 0.6465 / 0.6180 / 0.6305 (first run 0.6015 / 0.6325 / 0.6370 / 0.6265 / 0.6285).
- Later stages (`src/probes/bi_e5_retrain_compare.py`): the held final cross-encoder `final_ce_e5_dapt` scores the new candidates (stored scores reused for the 91.8% of pairs that are in both lists, 163,409 new test pairs and 17,086 new val pairs scored on the laptop, 14:05 - 15:13), then the same fusion settings (`fuse_grid.py final_ce_e5_dapt outputs/re --dense outputs/cands/rm_e5_emb.npz --set re_best:zd=1,help=0.5,len=0.5,ver=0.5,cat=1,gate=mass,out=5`). Scorer check: 200 stored val pairs scored again, mean |difference| 0.0037, max 0.0625 (score std 2.50).
- Not trained again: teacher, pseudo labels, final cross-encoder, review encoder (their held outputs come from the first run's candidates).

| stage (val, 2,000 queries) | first run (server) | trained again (laptop) |
|---|---|---|
| bi-encoder alone R@10 / R@100 | 0.6370 / - | 0.6465 / 0.9155 |
| hybrid, alpha picked on val | 0.3 | 0.3 |
| hybrid R@10 / R@30 / R@100 | 0.7085 / 0.8505 / 0.9530 | 0.7170 / 0.8555 / 0.9495 |
| final CE alone R@10 | 0.6955 | 0.6950 |
| final CE + 1.0 hybrid R@10 | 0.7540 | 0.7520 |
| full method R@10, no hubness / with hubness (inflated) | 0.8215 / 0.8630 | 0.8200 / 0.8630 |
| test: rank-1 is a train item / train items in top-10 | 0.598 / 2.30 | 0.600 / 2.31 |

| test lists, trained again vs first run (19,858 queries) | rank 1 identical | shared items in top-10 | identical top-10 sets |
|---|---|---|---|
| hybrid candidates (top-100: 91.8 of 100 shared) | 85.1% | 8.81 | 23.3% |
| final CE + hybrid (`final_ce_e5_dapt`) | 92.4% | 9.21 | 40.9% |
| full method (`re_best` vs `ab_full` = `best_e5_dapt`) | 95.1% | 9.23 | 41.0% |
| full method without hubness | 94.0% | 9.24 | 41.8% |

Files: `outputs/re/ckpt/ft_e5_c510` (419 MB), `outputs/re/cands/hybrid_e5_{val,test,train}.npz`, `outputs/re/cands/final_ce_e5_dapt_{val,test}_scores.npz`, `outputs/re/submissions/2021190616_{ft_e5_c510,hybrid_e5,final_ce_e5_dapt,re_best,re_nohub}.csv`. Logs `outputs/re_runner.log`, `outputs/re/logs/{ft_e5_c510,hybrid_e5,compare_score,fuse_grid_re_1217}.log`.

- Reading: every val number of the second run is within 1 point of the first run (full method 0.8200 vs 0.8215), although the lists are not the same (about 9.2 of 10 items shared, rank 1 the same for 95% of the queries). The later stages pull the two runs together: rank-1 agreement 85% (candidates) -> 92% (rerank) -> 95% (full method).
- Kaggle public scores of the second run's files (submitted 2026-12-17 17:07, user approved):

| file (`outputs/re/submissions/2021190616_*.csv`) | stage | first run | trained again | difference |
|---|---|---|---|---|
| `ft_e5_c510` | bi-encoder alone, exact search over the 50,000 items | 0.68929 (approximation: ranked inside the hybrid top-100) | 0.68345 | -0.58 |
| `hybrid_e5` | BM25 + bi-encoder, alpha 0.3 | 0.73743 | 0.73864 | +0.12 |
| `final_ce_e5_dapt` | final cross-encoder + 1.0 hybrid, depth 100 | 0.78859 | 0.78708 | -0.15 |
| `re_best` | full method | 0.88588 | 0.88478 | -0.11 |

- From the hybrid stage on, the two runs differ by 0.11 - 0.15 points on Kaggle, inside the noise of the public board (about 0.2). The dense-alone row compares an exact search (second run) with an approximation (first run), so its difference is not a clean comparison; 0.68345 is the exact dense-alone number.
- What this does not cover: the teacher, the pseudo labels, the final cross-encoder and the review encoder were not trained again. The quick reproduction path does not need the teacher checkpoint: its only outputs used later are the pseudo labels (`outputs/pseudo/final_teacher_e5_dapt.json`, held) and the final cross-encoder records the hashes of the candidates and pseudo labels it was trained on (`train_done.json`: cands `d24e8974...`, pseudo `279a3c72...`, both equal to the held files). The second run's candidates have another hash (`a3235897...`), so `run_final.sh` would train the final cross-encoder again if they replaced the held ones: the quick path starts from the held candidate files.

## Final choice and quick reproduction test (2026-12-17 17:15 - 17:25, laptop CPU)

Final submission (user decision, 2026-12-17): `best_e5_dapt`, Kaggle public 0.88588, the single new pipeline. Not chosen: `p25` (0.88981), the probability average with the old BERT pipeline (weight picked on the public board, needs both pipelines).

`run_final.sh` defaults now are the submitted run (`RETRIEVER=e5 CE_INIT=dapt TEACHER_DEPTHS=30`); the best file is copied to `./2021190616_final.csv`. New option `RESCORE=1` (scores again from the final cross-encoder's checkpoint and writes the review vectors again; not run end to end yet).

Test of the quick path: `git clone` of the repository (HEAD `3c3aee3` + the changed `run_final.sh`) into a scratch folder, `python src/pack_state.py unpack state_e5_dapt_full.zip`, `bash run_final.sh data 2021190616`.

- Steps `dapt bi hyb teacher pseudo final rm` skipped, the four fusions ran: 17:17:09 - 17:24:42 (7 min 33 s; the best version 5 min).
- Val R@10 as on the server: clean 0.7625, teacher 0.7720, final 0.7855, best 0.8215 / 0.8630 (no hubness / tau 2 lam 0.5).
- `2021190616_final.csv` vs the server-made submitted file `2021190616_best_e5_dapt.csv`: rank 1 identical 100.0%, identical top-10 sets 99.9%, identical rows 99.7%; byte-identical to the laptop-made `ab_full` (Kaggle 0.88588, the same score as the server file). `final_e5_dapt` and `teacher_e5_dapt`: byte-identical to the server files; `clean_e5_dapt` and `best_e5_dapt`: not byte-identical.
