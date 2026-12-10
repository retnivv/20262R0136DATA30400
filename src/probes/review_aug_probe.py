# Probe: does attaching train reviews to train items help on test? (Kaggle is the judge; val can only show the harm)
import sys, time, numpy as np
REPO, OUTDIR = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text, query_text, recall_at_k, write_submission
from bm25 import BM25
cat, train, test = load_data(REPO + "/data")
tr, va = train_val_split(train)
ids = np.array([c["item_id"] for c in cat])
fields = ["store", "features", "description"]
def build(rev_src):
    rv = {q["item_id"]: query_text(q) for q in rev_src}
    return [item_text(it, fields) + " " + rv.get(it["item_id"], "") for it in cat]
t0 = time.time()
b = BM25(3.0, 1.0).fit(build(tr))     # val: only train-split reviews attached (val gold items get none)
vp = ids[b.search([query_text(q) for q in va], mode="log")]
print(f"[val] BM25 + train-split reviews on items: R@10 {recall_at_k(vp.tolist(), [q['item_id'] for q in va]):.4f} (plain BM25 0.4845) {time.time()-t0:.0f}s")
b = BM25(3.0, 1.0).fit(build(train))  # test: all 20k train reviews attached
tp = ids[b.search([query_text(q) for q in test], mode="log")]
write_submission(f"{OUTDIR}/2021190616_bm25_revaug.csv", [q["query_id"] for q in test], tp.tolist())
gold = set(q["item_id"] for q in train)
print(f"[test] rank-1 is a train item: {np.mean([x in gold for x in tp[:,0]]):.3f}  ({time.time()-t0:.0f}s)")
