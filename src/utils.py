import csv
import gzip
import json
import random
from pathlib import Path

import numpy as np

TOP_K = 10
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(path):
    # data/ in the repo holds gzip copies (catalog.json.gz, ...); a plain .json next to it wins
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        with gzip.open(path.with_name(path.name + ".gz"), "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_data(data_dir):
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / "catalog.json")
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    return catalog, train, test


def train_val_split(train, n_val=2000, seed=SEED):
    # fixed split so every method is scored on the same 2,000 queries
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[:n_val])
    tr = [q for i, q in enumerate(train) if i not in val_idx]
    va = [q for i, q in enumerate(train) if i in val_idx]
    return tr, va


def smoke_subset(catalog, train, val, test, limit):
    # tiny version of the data for checking code on CPU (same rule as finetune.py --limit)
    train, val, test = train[:limit], val[:limit // 2], test[:limit // 2]
    keep = {q["item_id"] for q in train + val}
    catalog = [it for it in catalog if it["item_id"] in keep] + \
              [it for it in catalog if it["item_id"] not in keep][:limit * 3]
    return catalog, train, val, test


def load_pseudo(path, val, test):
    # pseudo-labelled queries written by self_train.py: [{"query_id", "item_id", ...}, ...]
    # -> train-style dicts (reviews of the val/test query + the predicted item)
    by_id = {q["query_id"]: q for q in val + test}
    rows = [r for r in load_json(path) if r["query_id"] in by_id]
    return [{"query_id": r["query_id"], "reviews": by_id[r["query_id"]]["reviews"], "item_id": r["item_id"]}
            for r in rows]


def item_text(item, fields=("title", "store", "features", "description")):
    return " ".join(item[f] for f in fields if item.get(f))


def query_text(query):
    return " ".join(r["text"] for r in query["reviews"])


def recall_at_k(preds, golds, k=TOP_K):
    hit = sum(g in p[:k] for p, g in zip(preds, golds))
    return hit / len(golds)


def topk_from_scores(scores, k=TOP_K):
    # scores: (n_query, n_item) array, returns column indices sorted by score
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def write_submission(path, query_ids, ranked_item_ids):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for qid, items in zip(query_ids, ranked_item_ids):
            assert len(set(items)) == TOP_K, qid
            w.writerow([qid] + list(items))


def save_predictions(path, query_ids, ranked_item_ids):
    # keep top-10 per query around for error analysis later
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({q: list(p) for q, p in zip(query_ids, ranked_item_ids)}, f)
