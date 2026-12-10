# Hubness reduction (inverted / dual softmax): an item that many queries score highly gets pushed down.
# Pool = val + test queries' top-100 lists; tuned on val R@10.
import sys, numpy as np
REPO, OUT = sys.argv[1], sys.argv[2]; sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split
cat, train, test = load_data(REPO + "/data"); _, va = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gv = np.array([pos[q["item_id"]] for q in va])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
V, T = np.load(OUT + "/cands/st_final_val_scores.npz"), np.load(OUT + "/cands/st_final_test_scores.npz")
idx = np.vstack([V["idx"], T["idx"]]); s = np.vstack([z(V["ce"]) + 2 * z(V["hyb"]), z(T["ce"]) + 2 * z(T["hyb"])])
nv = len(va)
def r10(sc):
    top = np.take_along_axis(idx[:nv], np.argsort(-sc[:nv], 1)[:, :10], 1); return (top == gv[:, None]).any(1).mean()
print(f"base val R@10 {r10(s):.4f}")
flat = idx.ravel()
for tau in [0.5, 1.0, 2.0]:
    e = np.exp(s / tau - (s / tau).max())
    col = np.bincount(flat, weights=e.ravel(), minlength=len(cat))     # sum over queries of exp(s/tau) per item
    for lam in [0.25, 0.5, 1.0]:
        s2 = s / tau - lam * np.log(col[idx] + 1e-30)
        print(f"tau {tau} lam {lam}: val R@10 {r10(s2):.4f}")
