# Hubness reduction over the TEST pool on top of the current best pipeline (Kaggle 0.73270), 2026-12-11.
# base = z(ce) + w z(hyb) + 1.0 z(review-augmented BM25) over the st_final top-100 (as fuse_probe.py, w=1).
# Inverted softmax: s' = s/tau - lam * log(sum over test queries that list the item of exp(s/tau)).
# An item that many test queries rank high is pushed down. Train gold items are all distinct, so if test was built
# the same way, an item can be the answer of at most one test query (assumption, not checkable without labels).
# Val check (no labels of test used): same transform with the pool = val + test lists, base without the review term
# (val gold items have no train reviews), as dual_softmax_probe.py.
# usage: python src/probes/hub_submit.py REPO OUT DST [tau:lam ...]
import sys
import numpy as np

REPO, OUT, DST = sys.argv[1], sys.argv[2], sys.argv[3]
SETS = [tuple(map(float, a.split(":"))) for a in sys.argv[4:]] or [(2.0, 0.25), (1.0, 0.5), (2.0, 0.5)]
sys.path.insert(0, REPO + "/src")
from bm25 import BM25
from utils import item_text, load_data, query_text, train_val_split, write_submission

cat, train, test = load_data(REPO + "/data")
_, va = train_val_split(train)
ids = np.array([c["item_id"] for c in cat])
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

rv = {q["item_id"]: query_text(q) for q in train}
b = BM25(3.0, 1.0).fit([item_text(it, ["store", "features", "description"]) + " " + rv.get(it["item_id"], "") for it in cat])
T, V = np.load(OUT + "/cands/st_final_test_scores.npz"), np.load(OUT + "/cands/st_final_val_scores.npz")
idx_t, idx_v = T["idx"], V["idx"]
assert list(T["qids"]) == [q["query_id"] for q in test] if "qids" in T else True
qm = b.query_matrix([query_text(x) for x in test], "log")
rs = np.zeros(idx_t.shape, np.float32)
for s in range(0, len(test), 1000):
    rs[s:s + 1000] = np.take_along_axis((qm[s:s + 1000] @ b.W).toarray(), idx_t[s:s + 1000], 1)
base_t = z(T["ce"]) + float(T["w"]) * z(T["hyb"]) + 1.0 * z(rs)
base_v = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
print(f"w(hyb) test {float(T['w'])}, val {float(V['w'])}; review BM25 weight 1.0 (Kaggle 0.73270 setting)")


def inv_softmax(s, idx, tau, lam):
    e = np.exp(s / tau - (s / tau).max())
    col = np.bincount(idx.ravel(), weights=e.ravel(), minlength=len(cat))
    return s / tau - lam * np.log(col[idx] + 1e-30)


def top10(s, idx):
    return np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)


def shared_rank1(top):
    c = np.bincount(top[:, 0], minlength=len(cat))
    return (c[top[:, 0]] > 1).mean()


is_train = np.isin(ids, list(rv))
nv = len(va)
pool_idx = np.vstack([idx_v, idx_t])
pool_s = np.vstack([base_v, z(T["ce"]) + float(T["w"]) * z(T["hyb"])])
tb = top10(base_t, idx_t)
print(f"base: val R@10 {(top10(base_v, idx_v) == gv[:, None]).any(1).mean():.4f} | test rank-1 shared by >1 query "
      f"{shared_rank1(tb):.3f}, rank-1 is a train item {is_train[tb[:, 0]].mean():.3f}")
qids = [q["query_id"] for q in test]
write_submission(f"{DST}/2021190616_hub_base.csv", qids, ids[tb].tolist())
for tau, lam in SETS:
    sv = inv_softmax(pool_s, pool_idx, tau, lam)[:nv]
    r_v = (top10(sv, idx_v) == gv[:, None]).any(1).mean()
    st = inv_softmax(base_t, idx_t, tau, lam)
    tt = top10(st, idx_t)
    changed = (tt[:, 0] != tb[:, 0]).mean()
    same10 = np.mean([len(set(a) & set(c)) for a, c in zip(tt, tb)])
    print(f"tau {tau} lam {lam}: val R@10 {r_v:.4f} | test rank-1 shared {shared_rank1(tt):.3f}, rank-1 changed {changed:.3f}, "
          f"top-10 overlap with base {same10:.2f}/10, rank-1 train item {is_train[tt[:, 0]].mean():.3f}")
    write_submission(f"{DST}/2021190616_hub_t{tau:g}_l{lam:g}.csv", qids, ids[tt].tolist())
