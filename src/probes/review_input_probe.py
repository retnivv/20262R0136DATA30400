# BM25 on val: how should the 5 reviews be turned into a query?
#   concat (current) vs per-review search fused (score sum, z-score sum, RRF), noise cleaning, dropping 1-2 star reviews.
# usage: python src/probes/review_input_probe.py [repo_dir]
import re
import sys

import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text  # noqa: E402
from bm25 import BM25  # noqa: E402

cat, train, test = load_data(REPO + "/data")
_, va = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gold = np.array([pos[q["item_id"]] for q in va])
bm = BM25(3.0, 1.0).fit([item_text(c) for c in cat])

NOISE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]|<br\s*/?>|https?://\S+", re.I)
clean = lambda t: NOISE.sub(" ", t)


def scores(texts):
    q = bm.query_matrix(texts, "log")
    return np.vstack([(q[s:s + 500] @ bm.W).toarray() for s in range(0, q.shape[0], 500)])


def r10(S):
    top = np.argpartition(-S, 10, axis=1)[:, :10]
    return (top == gold[:, None]).any(1).mean()


def report(name, S):
    print(f"{name:55s} R@10 {r10(S):.4f}")


report("concat 5 reviews (current)", scores([" ".join(r["text"] for r in q["reviews"]) for q in va]))
report("concat, noise removed", scores([" ".join(clean(r["text"]) for r in q["reviews"]) for q in va]))

# one BM25 search per review, then fuse the 5 result lists (one review slot at a time to save memory)
rate = np.array([[r["rating"] for r in q["reviews"]] for q in va])
n = len(cat)
raw, zsum, rrf, zw = (np.zeros((len(va), n), np.float32) for _ in range(4))
for j in range(5):
    P = scores([clean(q["reviews"][j]["text"]) for q in va]).astype(np.float32)
    raw += P
    Z = (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-6)
    zsum += Z
    zw += Z * np.where(rate[:, j] <= 2, 0.5, 1.0)[:, None]
    top = np.argsort(-P, axis=1)[:, :1000]                    # RRF over each review's top-1000
    np.put_along_axis(rrf, top, np.take_along_axis(rrf, top, 1) + 1.0 / (60 + np.arange(1, 1001)), axis=1)
    del P, Z
report("per review: sum of raw scores", raw)
report("per review: sum of z-scores", zsum)
report("per review: RRF (k=60, top-1000 each)", rrf)
report("per review z-sum, 1-2 star reviews weighted 0.5", zw)
C = scores([" ".join(clean(r["text"]) for r in q["reviews"]) for q in va])
Cz = (C - C.mean(1, keepdims=True)) / (C.std(1, keepdims=True) + 1e-6)
report("concat z + per-review z-sum / 5 (ensemble)", Cz + zsum / 5)

# rating heuristics on the concatenated query
for lo in [2, 3]:
    keep = [" ".join(clean(r["text"]) for r in q["reviews"] if r["rating"] > lo) or
            " ".join(clean(r["text"]) for r in q["reviews"]) for q in va]
    report(f"concat, drop reviews rated <= {lo} (keep all if none left)", scores(keep))

# how much does cutting the query hurt? (bi-encoder cuts at 384 BERT tokens ~ 295 words, CE shares 512 with the item)
full = [" ".join(clean(r["text"]) for r in q["reviews"]) for q in va]
for nw in [100, 200, 295]:
    report(f"concat, first {nw} words only", scores([" ".join(t.split()[:nw]) for t in full]))
