# EDA notes

Produced by `python src/eda.py --data_dir data`. Raw numbers are in `outputs/eda_stats.json`, plots in `figures/`.

## Catalog (50,000 items)

| field | empty | words (median / p90) |
|---|---|---|
| title | 0% | 19 / 30 |
| store | 0.1% | 1 / 2 |
| features | 2.5% | 115 / 250 |
| description | 39.7% | 29 / 196 |

- 23,549 distinct stores, so the store name alone narrows things down a lot when it appears.
- No two items share the exact same title.
- Description is missing for ~40% of items -> can't rely on it alone.

## Reviews

- Train and test look alike: median 49 vs 51 words per review, ~290-300 words per query (5 reviews). (`figures/review_length.png`)
- Ratings are skewed to 5 stars (~60%). 1-star reviews are ~12%; these tend to talk about problems (broken, returned) rather than the product itself.
- Almost no very short reviews (0.1% have <= 5 words).
- Some reviews carry noise like `[[VIDEOID:...]]` tags and emojis.

## Categories

- 500 leaf categories, every path has depth 4, and all 500 appear in train.
- Kitchen & Dining dominates (11,635 / 20,000 train queries). (`figures/top_level_category.png`)
- Items per leaf: median 20, max 190. Counts are round numbers (multiples of 5/10), so the train set looks sampled per category. (`figures/leaf_category_freq.png`)

## How much of the product is visible in the reviews

- On average only 40% of the (non-stopword) title words show up somewhere in the 5 reviews (median 35%). (`figures/title_coverage.png`)
- 1% of queries share no title word at all with their reviews.
- The store name is written in the reviews for only 18% of queries.

Takeaway: reviews describe the product indirectly (use, size, color, quality) more than they name it, so pure word matching has a ceiling. This is the main motivation for trying dense retrieval and then fine-tuning on the train pairs.

## Open question

- Train has 20,000 distinct items, all inside the catalog. Whether test items overlap with train items is unknown. Removing train items from the test candidate list could help a lot but might count as using hidden label information -> ask the TA before using it.
