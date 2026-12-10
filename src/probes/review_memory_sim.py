# Validation stand-in for "the test item may have train reviews" (val gold items never do).
# Query = reviews 3-5 of a val instance. Reviews 1-2 of 40% of val gold items, and of every
# train-split item, are attached to the item text ("memory"). BM25 k1=3 b=1, log query weights.
# usage: python src/probes/review_memory_sim.py [repo_dir]
import random
import sys

import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text  # noqa: E402
from bm25 import BM25  # noqa: E402

cat, train, test = load_data(REPO + "/data")
tr, va = train_val_split(train)
ids = [c["item_id"] for c in cat]
pos = {x: i for i, x in enumerate(ids)}
txt = lambda rs: " ".join(r["text"] for r in rs)
meta = [item_text(c, ["store", "features", "description"]) for c in cat]
gv = np.array([pos[q["item_id"]] for q in va])
Q = [txt(q["reviews"][2:]) for q in va]
has = np.array([random.Random(42 + i).random() < 0.4 for i in range(len(va))])


def run(docs):
    t = BM25(3.0, 1.0).fit(docs).search(Q, k=10, mode="log")
    hit = (t == gv[:, None]).any(1)
    return hit.mean(), hit[has].mean(), hit[~has].mean()


print("metadata only           R@10 all %.3f | gold has reviews %.3f | gold has none %.3f" % run(meta))
mem = {pos[q["item_id"]]: txt(q["reviews"][:2]) for q in tr}
for i, q in enumerate(va):
    if has[i]:
        mem[gv[i]] = txt(q["reviews"][:2])
print("metadata + 2 reviews    R@10 all %.3f | gold has reviews %.3f | gold has none %.3f"
      % run([m + " " + mem.get(i, "") for i, m in enumerate(meta)]))
