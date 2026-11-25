import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import load_data

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a an the and or of to in on for with is it this that was are be as at by from my i
you we they he she but not so if very have has had its it's were will would can just one all
our your their them me us do did does no yes than then too also out up""".split())


def toks(s):
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


def describe(xs):
    xs = np.asarray(xs)
    return {"mean": round(float(xs.mean()), 1), "median": float(np.median(xs)),
            "p90": float(np.percentile(xs, 90)), "max": int(xs.max())}


def main(args):
    catalog, train, test = load_data(args.data_dir)
    taxonomy = Path(args.data_dir, "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
    taxonomy = [t for t in taxonomy if t.strip()]
    item_by_id = {it["item_id"]: it for it in catalog}
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    # --- catalog
    fields = ["title", "store", "features", "description"]
    stats["catalog_size"] = len(catalog)
    stats["catalog_empty_ratio"] = {f: round(sum(not it[f].strip() for it in catalog) / len(catalog), 3)
                                    for f in fields}
    stats["catalog_words"] = {f: describe([len(it[f].split()) for it in catalog]) for f in fields}
    stats["n_stores"] = len({it["store"] for it in catalog if it["store"]})
    title_cnt = Counter(it["title"].strip().lower() for it in catalog)
    stats["items_sharing_title"] = sum(c for c in title_cnt.values() if c > 1)

    # --- reviews
    def review_stats(queries):
        lens = [len(r["text"].split()) for q in queries for r in q["reviews"]]
        qlens = [sum(len(r["text"].split()) for r in q["reviews"]) for q in queries]
        ratings = Counter(r["rating"] for q in queries for r in q["reviews"])
        verified = np.mean([r["verified_purchase"] for q in queries for r in q["reviews"]])
        short = np.mean([l <= 5 for l in lens])
        return {"words_per_review": describe(lens), "words_per_query": describe(qlens),
                "rating_dist": {str(k): v for k, v in sorted(ratings.items())},
                "verified_ratio": round(float(verified), 3),
                "review_le_5_words_ratio": round(float(short), 3)}, lens

    stats["train_reviews"], train_lens = review_stats(train)
    stats["test_reviews"], test_lens = review_stats(test)

    # --- categories
    cats = Counter(q["category_path"] for q in train)
    stats["n_category_in_train"] = len(cats)
    stats["n_category_in_taxonomy"] = len(taxonomy)
    stats["train_category_not_in_taxonomy"] = sum(c not in set(taxonomy) for c in cats)
    stats["depth_dist"] = dict(Counter(len(c.split(" > ")) for c in taxonomy))
    top = Counter(q["category_path"].split(" > ")[0] for q in train)
    stats["top_level_dist"] = dict(top.most_common())
    stats["items_per_leaf"] = describe(list(cats.values()))

    # --- how much of the product shows up in its reviews
    title_cov, store_hit, any_title_word = [], [], []
    for q in train:
        it = item_by_id[q["item_id"]]
        rv = set(toks(" ".join(r["text"] for r in q["reviews"])))
        tt = set(toks(it["title"]))
        if tt:
            cov = len(tt & rv) / len(tt)
            title_cov.append(cov)
            any_title_word.append(cov > 0)
        if it["store"].strip():
            store_hit.append(it["store"].lower() in " ".join(r["text"] for r in q["reviews"]).lower())
    stats["title_token_coverage_by_reviews"] = describe(title_cov)
    stats["queries_with_no_title_word"] = round(1 - float(np.mean(any_title_word)), 3)
    stats["store_name_mentioned_ratio"] = round(float(np.mean(store_hit)), 3)

    # --- train / test item overlap is unknown; just record the sizes
    stats["n_train_items"] = len({q["item_id"] for q in train})
    stats["n_test_queries"] = len(test)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # --- figures
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0, 205, 5)
    ax.hist(np.clip(train_lens, 0, 200), bins=bins, alpha=.6, label="train", density=True)
    ax.hist(np.clip(test_lens, 0, 200), bins=bins, alpha=.6, label="test", density=True)
    ax.set_xlabel("words per review (clipped at 200)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "review_length.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    names, vals = zip(*top.most_common())
    ax.barh(names[::-1], vals[::-1])
    ax.set_xlabel("# train instances")
    fig.tight_layout()
    fig.savefig(fig_dir / "top_level_category.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(sorted(cats.values(), reverse=True))
    ax.set_yscale("log")
    ax.set_xlabel("leaf category rank")
    ax.set_ylabel("# train instances")
    fig.tight_layout()
    fig.savefig(fig_dir / "leaf_category_freq.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(title_cov, bins=20)
    ax.set_xlabel("fraction of title words found in the 5 reviews")
    ax.set_ylabel("# train instances")
    fig.tight_layout()
    fig.savefig(fig_dir / "title_coverage.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--fig_dir", default="figures")
    main(p.parse_args())
