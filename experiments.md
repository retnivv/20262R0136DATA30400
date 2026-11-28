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
| 2026-11-27 | FT e5 + LTR | listwise, 3 hard negs, 4 epochs | 0.3005 | 0.6225 | |
| 2026-11-27 | FT e5 + LTR | pairwise (hinge, margin 0.1), 3 hard negs, 4 epochs | 0.3070 | 0.6170 | |
| 2026-11-27 | FT e5 + LTR | pointwise (BCE), 3 hard negs, 4 epochs | 0.1625 | 0.4425 | |
| 2026-11-27 | FT e5 + LTR | listwise, in-batch negatives only, 4 epochs | 0.2820 | 0.6020 | |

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

## Dense model choice

Rule: pretrained models must not be fine-tuned on Amazon product data.
- `intfloat/e5-base-v2`: pretraining pairs from Wikipedia, Reddit, Common Crawl, StackExchange, S2ORC, News (+SimpleWiki, GooAQ, WikiHow, Yahoo Answers); fine-tuned on NLI, MS-MARCO, NQ (E5 paper, arXiv:2212.03533, Table 9 and Sec. 4.2). Amazon datasets appear only in MTEB evaluation, not training. -> used.
- `BAAI/bge-*`: English training list not documented on the card; the BGE data release includes Amazon-Review-Zh -> avoided.
