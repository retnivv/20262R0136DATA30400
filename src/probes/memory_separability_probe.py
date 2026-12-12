# Can a query be recognised as a "memory query" (its item has train reviews) without labels?  python check18.py DST
# val (18k memory) holds no memory query = null distribution of any per-query statistic. test (18k memory) = 36% memory
# queries (catalog share) + 64% null. Share of test above a val quantile -> implied share of memory queries caught.
import sys, numpy as np
DST = sys.argv[1]; PI = 18000 / 50000
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
V = np.load("outputs/cands/final_teacher_val_scores.npz"); T = np.load("outputs/cands/final_teacher_test_scores.npz")
iv, it = V["idx"], T["idx"]; mv, mt = z(V["ce"]) + float(V["w"]) * z(V["hyb"]), z(T["ce"]) + float(T["w"]) * z(T["hyb"])
A, B = (np.load(f"{DST}/mem_{t}.npz") for t in ("val18", "test18"))
k = {n: i for i, n in enumerate(A["names"])}
def lsm(x, mask, t=1.1):
    x = np.where(mask, x / t, -np.inf); mx = x.max(1, keepdims=True); mx = np.where(np.isfinite(mx), mx, 0)
    return x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-30)
def lse(x): mx = x.max(1, keepdims=True); return (mx + np.log(np.exp(x - mx).sum(1, keepdims=True)))[:, 0]
def gates(M, idx, meta, w):
    mc = M["mem"][idx]; Ec = sum(x * M["fc"][:, :, k[n]] for n, x in w.items()); Eg = sum(x * M["ft"][:, :, k[n]] for n, x in w.items())
    Em = np.where(mc, Ec, -1e9); s = np.sort(Em, 1)
    return {"cand max": s[:, -1], "cand max - 2nd": s[:, -1] - s[:, -2], "global max": Eg.max(1), "global max - 2nd": np.sort(Eg, 1)[:, -1] - np.sort(Eg, 1)[:, -2],
            "cand lse(prior+E)": lse(np.where(mc, lsm(meta, mc) + Ec, -1e9)), "cand lse(all-prior+E)": lse(np.where(mc, lsm(meta, np.ones_like(mc)) + Ec, -1e9))}
for w in ({"zr": .5}, {"zr": .5, "t1": .25}, {"zr": .5, "t1": .5}, {"zr": .5, "t1": 1}, {"zr": .5, "t1": .5, "help": .25}, {"zr": .5, "t1": .5, "help": .5},
          {"zr": .5, "t1": .5, "help": .5, "len": .5, "ver": .5}, {"zr": .25, "t1": .5, "help": .5}, {"zr": 1, "t1": .5, "help": .5}, {"t1": .5, "help": .5}):
    gv_, gt_ = gates(A, iv, mv, w), gates(B, it, mt, w); print(str(w))
    for n in gv_:
        out = []
        for q in (0.90, 0.95, 0.99):
            th = np.quantile(gv_[n], q); sh = (gt_[n] > th).mean(); out.append(f"val q{q:.2f}: test above {sh:.3f} -> memory caught {(sh - (1 - q) * (1 - PI)) / PI:.3f}")
        print(f"   {n:22s} " + " | ".join(out))
