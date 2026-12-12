# Can a label-free statistic tell "memory" test queries (answer = a train item) from the rest? (2026-12-12, CPU, ~5 min)
# val = null: its gold is never a train-split item. For each statistic, the largest gap between the test and the val
# distribution is a lower bound of (share of memory queries) x (how well the statistic separates them); a perfect
# separator would reach the share itself (~0.36 for the 18k train-split memory).
# Caveat: val is not an exact null (see n_mem: val candidate lists hold more train items than test lists).
# usage: python src/probes/memory_gate_probe.py REPO OUT FEATS.npz [SCORES=final_teacher]
import sys, time
import numpy as np
REPO, OUT, DST = sys.argv[1], sys.argv[2], sys.argv[3]
SCORES = sys.argv[4] if len(sys.argv) > 4 else "final_teacher"
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, query_text
from bm25 import BM25
catalog, full, test = load_data(REPO + "/data")
tr, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(catalog)}
gv = np.array([pos[q["item_id"]] for q in val])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
V = np.load(f"{OUT}/cands/{SCORES}_val_scores.npz"); T = np.load(f"{OUT}/cands/{SCORES}_test_scores.npz")
N = len(catalog)
def rev_full(queries, src):
    """review-to-review BM25 of every query against every train review set -> per query: z-scored scores on catalog positions"""
    b = BM25(3.0, 1.0).fit([query_text(q) for q in src])
    qm = b.query_matrix([query_text(q) for q in queries], "log")
    item = np.array([pos[q["item_id"]] for q in src])
    return b, qm, item
def feats(queries, S, src):
    b, qm, item = rev_full(queries, src)
    idx = S["idx"]; meta = z(S["ce"]) + z(S["hyb"])
    mem = np.zeros(N, bool); mem[item] = True
    col = np.full(N, -1); col[item] = np.arange(len(item))
    F = {k: np.zeros(len(queries), np.float32) for k in ("top_z", "margin_rel", "top_in10", "top_meta_rank", "top_meta_z", "gap", "best_mem_meta", "n_mem")}
    ZR = np.zeros(idx.shape, np.float32)  # review z-score of each candidate (0 for non-memory items)
    for s0 in range(0, len(queries), 1000):
        m = (qm[s0:s0 + 1000] @ b.W).toarray()
        mu, sd = m.mean(1, keepdims=True), m.std(1, keepdims=True) + 1e-6
        zr = (m - mu) / sd
        for i in range(len(m)):
            q = s0 + i
            o = np.argsort(-zr[i])[:2]
            F["top_z"][q] = zr[i, o[0]]
            F["margin_rel"][q] = (m[i, o[0]] - m[i, o[1]]) / (m[i, o[0]] + 1e-6)
            c = idx[q]; cm = mem[c]
            ZR[q, cm] = zr[i, col[c[cm]]]
            order = np.argsort(-meta[q]); rank = np.empty(100, int); rank[order] = np.arange(100)
            hit = np.where(c == item[o[0]])[0]
            F["top_in10"][q] = float(len(hit) and rank[hit[0]] < 10)
            F["top_meta_rank"][q] = rank[hit[0]] if len(hit) else 150
            F["top_meta_z"][q] = meta[q, hit[0]] if len(hit) else meta[q].min() - 1
            F["n_mem"][q] = cm.sum()
            F["best_mem_meta"][q] = meta[q][cm].max() - meta[q][~cm].max() if cm.any() and (~cm).any() else 0
    for w in (0.5, 1.0, 2.0):
        fused = meta + w * ZR
        mA = np.where(mem[idx], fused, -1e9).max(1); mB = np.where(~mem[idx], meta, -1e9).max(1)
        F[f"gap_w{w}"] = (mA - mB).astype(np.float32)
    del F["gap"]
    return F, ZR, mem
t0 = time.time()
Fv, ZRv, memv = feats(val, V, tr); print(f"val features ({time.time() - t0:.0f}s)")
Ft, ZRt, _ = feats(test, T, tr); print(f"test features, 18k memory ({time.time() - t0:.0f}s)")
print("\nstatistic: best gap between the test and val distributions (>= p * separability; perfect = p ~ 0.36)")
for k in Fv:
    a, b_ = Fv[k], Ft[k]
    th = np.quantile(np.concatenate([a, b_]), np.linspace(0.01, 0.99, 99))
    d = np.array([(b_ > t).mean() - (a > t).mean() for t in th])
    j = np.abs(d).argmax()
    print(f"  {k:14s} max gap {d[j]:+.3f} at threshold {th[j]:.3f} (val above {float((a > th[j]).mean()):.3f}, test above {float((b_ > th[j]).mean()):.3f})")
np.savez_compressed(DST, ZRv=ZRv, ZRt18=ZRt, **{"v_" + k: v for k, v in Fv.items()}, **{"t_" + k: v for k, v in Ft.items()})
