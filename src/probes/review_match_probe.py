# How many test queries look like "another review set of a train item"?
# Null = val queries (their items never appear in the train split), searched against the 18k train-split review sets.
import sys, numpy as np
REPO = sys.argv[1]; sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, query_text
from bm25 import BM25
cat, train, test = load_data(REPO + "/data"); tr, va = train_val_split(train)
b = BM25(1.2, 0.75).fit([query_text(q) for q in tr])
def top2(qs):
    q = b.query_matrix([query_text(x) for x in qs], "log"); out = []
    for s in range(0, q.shape[0], 1000):
        sc = (q[s:s+1000] @ b.W).toarray(); p = np.partition(-sc, 1, axis=1)[:, :2]; out.append(-np.sort(p, 1))
    return np.vstack(out)
nv, nt = top2(va), top2(test)
def feat(x): return x[:, 0] - x[:, 1]   # margin between best and 2nd-best train review set
fv, ft = feat(nv), feat(nt)
print("margin(best - 2nd) of review-to-review BM25 against 18k train-split review sets")
for q in [0.9, 0.95, 0.99, 0.999]:
    t = np.quantile(fv, q); print(f"  null (val) {q:.3f} quantile = {t:6.2f} -> test above it: {(ft > t).mean():.3f}  (null rate {1-q:.3f})")
print(f"  mean margin: val {fv.mean():.2f}, test {ft.mean():.2f}")
