# CPU check: are test answers likely outside the train gold set, and do test queries share items?
import sys, numpy as np, collections
REPO = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split
cat, train, test = load_data(REPO + "/data")
tr, va = train_val_split(train)
ids = np.array([c["item_id"] for c in cat]); pos = {x: i for i, x in enumerate(ids)}
gold_all = np.zeros(len(ids), bool); gold_all[[pos[q["item_id"]] for q in train]] = True
gold_tr = np.zeros(len(ids), bool); gold_tr[[pos[q["item_id"]] for q in tr]] = True
gv = np.array([pos[q["item_id"]] for q in va])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
def ranked(d):
    s = z(d["ce"]) + float(d["w"]) * z(d["hyb"]); o = np.argsort(-s, 1)
    return np.take_along_axis(d["idx"], o, 1), np.take_along_axis(s, o, 1)
V = np.load(OUT + "/cands/st_final_val_scores.npz"); T = np.load(OUT + "/cands/st_final_test_scores.npz")
vt, vs = ranked(V); tt, ts = ranked(T)
r10 = lambda top: (top[:, :10] == gv[:, None]).any(1).mean()
print(f"catalog {len(ids)}, train gold items {gold_all.sum()}, test queries {len(test)}")
print(f"\n[val] R@10 now {r10(vt):.4f}, R@100 {(vt == gv[:, None]).any(1).mean():.4f}")
print(f"[val] share of top-10 slots that are train-split gold items: {gold_tr[vt[:, :10]].mean():.3f}")
def drop(top, mask):
    out = np.full((len(top), 10), -1)
    for i, row in enumerate(top):
        k = row[~mask[row]][:10]; out[i, :len(k)] = k
    return out
print(f"[val] R@10 if train-split gold items removed from candidates: {r10(drop(vt, gold_tr)):.4f}")
m = ts[:, 0] - ts[:, 1]
print("\n[test] share of rank-1 predictions that are train gold items, by confidence margin")
print("  (if test answers were drawn from the whole catalog: ~0.40; if disjoint from train: ~0.0 at high confidence)")
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 6), (6, 99)]:
    k = (m >= lo) & (m < hi); print(f"  margin {lo}-{hi}: n={k.sum():5d}  train-gold share {gold_all[tt[k, 0]].mean():.3f}")
print(f"[test] share of top-10 slots that are train gold items: {gold_all[tt[:, :10]].mean():.3f}")
c = collections.Counter(tt[:, 0]); print(f"[test] distinct rank-1 items {len(c)} of {len(tt)}; items picked by >1 query: {sum(v > 1 for v in c.values())}")
cv = collections.Counter(vt[:, 0]); print(f"[val]  distinct rank-1 items {len(cv)} of {len(vt)}")
print(f"[val]  are val gold items distinct? {len(set(gv)) == len(gv)}")
