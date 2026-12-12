# Dense review-to-review score (chunks + LSE) of a bi-encoder as a memory feature, judged by the timestamps.
# python check22.py DST EMB_NPZ NAME      (run from the repo root; EMB_NPZ = cache written by review_dense_probe.py)
# judge: the time LLR of the train candidate that the TEXT evidence ranks first (meta + text scores, no time).
# A true match has LLR > 0 far more often than a false one; val (train-split memory) has no true match.
import sys, numpy as np
sys.path.insert(0, "src")
from utils import load_data, train_val_split
DST, EMB, NAME = sys.argv[1:4]; TAU = 0.05; t = 1.1
cat, full, test = load_data("data"); tr, va = train_val_split(full); N = len(cat)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
Z = np.load(EMB); E = {n: (Z[n + "_emb"], Z[n + "_own"]) for n in ("val", "test", "full")}
row = {q["query_id"]: i for i, q in enumerate(full)}; emb, own = E["full"]; cnt = np.bincount(own); start = np.cumsum(cnt) - cnt
keep = np.array([row[q["query_id"]] for q in tr])
E["tr"] = (emb[np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])], np.repeat(np.arange(len(keep)), cnt[keep]))
def dense_at(q, m, src, idx):
    Eq, oq = E[q]; Em, om = E[m]; cq, cm = np.bincount(oq), np.bincount(om)
    qs, ms = np.concatenate([[0], np.cumsum(cq)]), np.cumsum(cm) - cm
    item = np.array([pos[x["item_id"]] for x in src]); mem = np.zeros(N, bool); mem[item] = True; col = np.zeros(N, int); col[item] = np.arange(len(item))
    out = np.zeros(idx.shape, np.float32)
    for s in range(0, len(cq), 500):
        e = min(s + 500, len(cq)); sim = Eq[qs[s]:qs[e]] @ Em.T; loc = qs[s:e] - qs[s]; ex = np.exp(sim / TAU)
        bm_ = TAU * np.log(np.add.reduceat(ex, ms, axis=1) / cm[None, :]); bq_ = TAU * np.log(np.add.reduceat(ex, loc, axis=0) / cq[s:e, None])
        m_ = (np.add.reduceat(bm_, loc, axis=0) / cq[s:e, None] + np.add.reduceat(bq_, ms, axis=1) / cm[None, :]) / 2
        zz = (m_ - m_.mean(1, keepdims=True)) / (m_.std(1, keepdims=True) + 1e-6); c = idx[s:e]
        out[s:e] = np.where(mem[c], np.take_along_axis(zz, col[c], 1), 0)
    return out
V = np.load("outputs/cands/final_teacher_val_scores.npz"); T = np.load("outputs/cands/final_teacher_test_scores.npz"); iv, it = V["idx"], T["idx"]
zd = {"val18": dense_at("val", "tr", tr, iv), "test18": dense_at("test", "tr", tr, it), "test20": dense_at("test", "full", full, it)}
np.savez(f"{DST}/zd_{NAME}.npz", **zd)
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
mv, mt = z(V["ce"]) + float(V["w"]) * z(V["hyb"]), z(T["ce"]) + float(T["w"]) * z(T["hyb"])
A, B = (np.load(f"{DST}/mem_{x}.npz") for x in ("val18", "test18")); k = {n: i for i, n in enumerate(A["names"])}
def judge(M, idx, meta, zdx, a, d):
    mc = M["mem"][idx]; s = np.where(mc, meta + a * M["fc"][:, :, k["zr"]] + d * zdx, -1e9); j = s.argmax(1); r = np.arange(len(idx))
    T1 = M["fc"][r, j, k["t1"]]; H = M["fc"][r, j, k["help"]]
    return (T1 > 0).mean(), (T1 > 3).mean(), (T1 + H > 3).mean()
print(f"[{NAME}] time judge of the text pick: share of picks with time LLR > 0 | > 3 | time + helpful > 3   (val / test / gap)")
for a, d in ((0, 0), (.5, 0), (1, 0), (0, .5), (0, 1), (.5, .5), (.5, 1), (1, 1), (1, .5), (.25, 1), (.5, 1.5), (.5, 2)):
    x, y = judge(A, iv, mv, zd["val18"], a, d), judge(B, it, mt, zd["test18"], a, d)
    print(f"  BM25 {a} dense {d}: " + " | ".join(f"{p:.3f} / {q:.3f} / {q - p:+.3f}" for p, q in zip(x, y)))
