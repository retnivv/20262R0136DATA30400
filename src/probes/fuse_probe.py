# Add a review-augmented BM25 score (train reviews appended to train items) to the best pipeline's top-100.
import sys, numpy as np
REPO, OUT, DST = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO + "/src")
from utils import load_data, item_text, query_text, write_submission
from bm25 import BM25
cat, train, test = load_data(REPO + "/data")
ids = np.array([c["item_id"] for c in cat])
rv = {q["item_id"]: query_text(q) for q in train}
b = BM25(3.0, 1.0).fit([item_text(it, ["store", "features", "description"]) + " " + rv.get(it["item_id"], "") for it in cat])
T = np.load(OUT + "/cands/st_final_test_scores.npz"); idx = T["idx"]
q = b.query_matrix([query_text(x) for x in test], "log"); rs = np.zeros(idx.shape, np.float32)
for s in range(0, len(test), 1000):
    sc = (q[s:s+1000] @ b.W).toarray(); rs[s:s+1000] = np.take_along_axis(sc, idx[s:s+1000], 1)
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
base = z(T["ce"]) + float(T["w"]) * z(T["hyb"])
gold = np.isin(ids, list(rv))
for w in [1.0, 2.0, 4.0]:
    s = base + w * z(rs); top = np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)
    print(f"w={w}: rank-1 is a train item {gold[top[:,0]].mean():.3f}")
    write_submission(f"{DST}/2021190616_fuse_revaug_w{w:g}.csv", [x["query_id"] for x in test], ids[top].tolist())
