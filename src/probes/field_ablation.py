# Which catalog fields carry the signal? BM25 (k1=3, b=1, log query) val R@10 per field set.
# usage: python src/probes/field_ablation.py [repo_dir]
import sys
import numpy as np
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text, query_text  # noqa: E402
from bm25 import BM25  # noqa: E402
cat, train, _ = load_data(REPO + "/data")
_, va = train_val_split(train)
ids = np.array([c["item_id"] for c in cat])
Q = [query_text(q) for q in va]
g = [q["item_id"] for q in va]
for f in [("title",), ("store",), ("features",), ("description",), ("title", "store"), ("title", "features"),
          ("title", "store", "features"), ("title", "store", "features", "description")]:
    top = ids[BM25(3.0, 1.0).fit([item_text(c, f) or "empty" for c in cat]).search(Q, mode="log")]
    print(f"{' + '.join(f):40s} R@10 {np.mean([x in t for x, t in zip(g, top)]):.4f}")
