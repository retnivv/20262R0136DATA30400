# Experiment log

Validation = 2,000 train queries held out with seed 42 (`utils.train_val_split`), searched against the full 50k catalog.
Kaggle column is filled in after submitting.

| date | method | setting | val R@1 | val R@10 | Kaggle R@10 |
|---|---|---|---|---|---|
| 2026-11-25 | BM25 | k1=1.2 b=0.75, binary query terms (default) | 0.1300 | 0.3735 | |
| 2026-11-25 | BM25 | + log(1+tf) query weights | 0.1560 | 0.4120 | |
| 2026-11-25 | BM25 | log, k1=2.0 b=0.9 | 0.1880 | 0.4645 | |
| 2026-11-25 | BM25 | log, k1=3.0 b=1.0 (**chosen**) | 0.1995 | 0.4845 | 0.51586 (public) |
| 2026-11-25 | BM25 | log, k1=5.0 b=1.0 | 0.1975 | 0.4865 | |
| 2026-11-27 | dense (e5-base-v2) | mean of 5 review embeddings, max_len 256, zero-shot | 0.1380 | 0.4305 | |
| 2026-11-27 | dense (e5-base-v2) | 5 reviews concatenated, max_len 256, zero-shot | 0.1940 | 0.4755 | |
| 2026-11-27 | FT e5 + LTR | listwise (InfoNCE, tau 0.05), concat query, 3 hard negs, 2 epochs | 0.3105 | 0.6290 | |
| | FT e5 + LTR | pairwise (hinge, margin 0.1), 3 hard negs | | | |
| | FT e5 + LTR | pointwise (BCE), 3 hard negs | | | |
| | FT e5 + LTR | listwise, in-batch negatives only | | | |

## BM25 notes

- Doc = title + store + features + description. Dropping description hurt (0.3540 vs 0.3735 at default params).
- Repeating the title 2-3x did not help (0.3745 / 0.3680).
- Small b (0.5) was clearly worse; long docs need full length normalization.
- Higher k1 helped up to ~3, then flat. Picked k1=3.0 b=1.0 rather than 5.0 since the gap is within noise (4 queries out of 2,000).

## Dense / fine-tuning notes

- Zero-shot e5 is below tuned BM25 (0.4755 vs 0.4845). Concatenating the 5 reviews beats averaging 5 separate embeddings (0.4755 vs 0.4305).
- Listwise fine-tuning: 563 steps/epoch at bs 32, ~10 min/epoch on one L4; whole run incl. negative mining and test encoding 26.5 min. Loss 2.93 (step 50) -> 0.75 (end of epoch 2), still going down.

## Dense model choice

Rule: pretrained models must not be fine-tuned on Amazon product data.
- `intfloat/e5-base-v2`: pretraining pairs from Wikipedia, Reddit, Common Crawl, StackExchange, S2ORC, News (+SimpleWiki, GooAQ, WikiHow, Yahoo Answers); fine-tuned on NLI, MS-MARCO, NQ (E5 paper, arXiv:2212.03533, Table 9 and Sec. 4.2). Amazon datasets appear only in MTEB evaluation, not training. -> used.
- `BAAI/bge-*`: English training list not documented on the card; the BGE data release includes Amazon-Review-Zh -> avoided.
