# Review timestamps as a likelihood ratio for "this query's reviews come from train item X". CPU prototype.
#   density of item X's review times: f_X(t) = (1 - eps) * mean_j Laplace_b(t - x_j) + eps * g(t),  g = density of all train review times
#   LLR(Q, X) = sum_i [ log f_X(q_i) - log g(q_i) ]     (b, eps fitted by leave-one-out on the 5 train reviews of each item)
# Train candidates get lam * LLR added to their logit (meta / t); non-train items get nothing (no review times known).
# Only provided fields are used (the timestamp of each review); no test label.
# usage (from the repo root): python src/probes/time_llr_probe.py DST      DST = folder for the trial CSVs
import sys, time, numpy as np
sys.path.insert(0, "src")
from bm25 import BM25
from utils import load_data, query_text, train_val_split, write_submission
DST = sys.argv[1]
cat, full, test = load_data("data"); tr, va = train_val_split(full); N = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
Y = 365.25 * 24 * 3600 * 1000
ts = lambda qs: np.array([[r["timestamp"] for r in q["reviews"]] for q in qs], float) / Y + 1970
T_full, T_tr, T_va, T_te = ts(full), ts(tr), ts(va), ts(test)
# background density of review times (years), from all train reviews, bins of 0.25 y, lightly smoothed
edges = np.arange(1999.0, 2025.01, 0.25); h = np.histogram(T_full.ravel(), edges)[0].astype(float) + 1.0
h = np.convolve(h, [0.25, 0.5, 0.25], mode="same"); gdens = h / h.sum() / 0.25
g = lambda t: gdens[np.clip(((t - edges[0]) / 0.25).astype(int), 0, len(gdens) - 1)]
def log_f(q, x, b, eps):  # q (..., nq), x (..., nx) -> (..., nq) log density of each q under the item's times x
    k = np.exp(-np.abs(q[..., :, None] - x[..., None, :]) / b) / (2 * b)
    return np.log((1 - eps) * k.mean(-1) + eps * g(q))
best = None
for b in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
    for eps in (0.02, 0.05, 0.1, 0.2, 0.3):
        ll = np.mean([log_f(T_tr[:, [i]], np.delete(T_tr, i, 1), b, eps).mean() for i in range(5)])
        if best is None or ll > best[0]: best = (ll, b, eps)
_, b, eps = best
print(f"fitted on the train split (leave-one-out): bandwidth {b} y, background share {eps}; mean log-lik {best[0]:.3f} vs background only {np.log(g(T_tr)).mean():.3f}")
def llr(Tq, Tm):  # (nq, nm_cands, ...) handled by caller; here Tq (n, 5), Tm (n, 5) -> (n,)
    return (log_f(Tq, Tm, b, eps) - np.log(g(Tq))).sum(-1)
# sanity with labels: split 2 + 3 of a train item vs another item of the same category (as check14)
rng = np.random.default_rng(0); P = np.array([rng.permutation(5) for _ in tr]); Tp = np.take_along_axis(T_tr, P, 1)
ck = np.array([q["category_path"] for q in tr]); neg = np.empty(len(tr), int)
for k in np.unique(ck):
    m = np.where(ck == k)[0]; neg[m] = np.roll(rng.permutation(m), 1) if len(m) > 1 else rng.integers(0, len(tr), len(m))
lp, ln = llr(Tp[:, :2], Tp[:, 2:]), llr(Tp[:, :2], Tp[neg][:, 2:])
a = np.concatenate([lp, ln]); r = a.argsort().argsort() + 1
print(f"LLR (2 query reviews vs 3 item reviews): same item mean {lp.mean():+.2f} median {np.median(lp):+.2f} | other item of the category mean {ln.mean():+.2f} median {np.median(ln):+.2f} | AUC {(r[:len(lp)].sum() - len(lp) * (len(lp) + 1) / 2) / (len(lp) * len(ln)):.3f}")
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
top10 = lambda s, idx: np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)
def cand_feats(queries, Tq, src, Tsrc, idx):
    """BM25 review-to-review z-score and time LLR at the candidate positions (0 for items without reviews)"""
    bm = BM25(3.0, 1.0).fit([query_text(q) for q in src]); qm = bm.query_matrix([query_text(q) for q in queries], "log")
    item = np.array([pos[q["item_id"]] for q in src]); mem = np.zeros(N, bool); mem[item] = True
    col = np.zeros(N, int); col[item] = np.arange(len(item))
    ZR = np.zeros(idx.shape, np.float32); L = np.zeros(idx.shape, np.float32)
    for s in range(0, len(queries), 1000):
        m = (qm[s:s + 1000] @ bm.W).toarray(); zr = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
        c = idx[s:s + 1000]; mc = mem[c]
        ZR[s:s + 1000] = np.where(mc, np.take_along_axis(zr, col[c], 1), 0)
        tq = np.repeat(Tq[s:s + 1000][:, None, :], c.shape[1], 1)                       # (q, 100, 5)
        L[s:s + 1000] = np.where(mc, (log_f(tq, Tsrc[col[c]], b, eps) - np.log(g(tq))).sum(-1), 0)
    return ZR, L, mem
def lsm(x, mask, t):
    x = np.where(mask, x / t, -np.inf); mx = x.max(1, keepdims=True); mx = np.where(np.isfinite(mx), mx, 0)
    return x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-30)
merged = lambda sA, sB, mc, p, t: t * np.where(mc, np.log(p) + lsm(sA, mc, t), np.log(1 - p) + lsm(sB, ~mc, t))
def inv_softmax(s, idx, tau, lam):
    e = np.exp(s / tau - (s / tau).max()); colsum = np.bincount(idx.ravel(), weights=e.ravel(), minlength=N)
    return s / tau - lam * np.log(colsum[idx] + 1e-30)
for base, out, scores, t in (("tch", "outputs", "final_teacher", 1.1), ("fin", "outputs/aws_results/results_1212_0853/outputs", "final_ce", 1.2)):
    V = np.load(f"{out}/cands/{scores}_val_scores.npz"); T = np.load(f"{out}/cands/{scores}_test_scores.npz")
    iv, it = V["idx"], T["idx"]; mv_, mt_ = z(V["ce"]) + float(V["w"]) * z(V["hyb"]), z(T["ce"]) + float(T["w"]) * z(T["hyb"])
    t0 = time.time()
    ZRv, Lv, mem18 = cand_feats(va, T_va, tr, T_tr, iv); ZRt, Lt, mem20 = cand_feats(test, T_te, full, T_full, it)
    cv, ct = mem18[iv], mem20[it]
    rv = lambda s: float((top10(s, iv) == gv[:, None]).any(1).mean())
    print(f"\n[{scores}] features ({time.time() - t0:.0f}s). time LLR of train candidates: val mean {Lv[cv].mean():+.2f}, share > 0: {(Lv[cv] > 0).mean():.3f} | test mean {Lt[ct].mean():+.2f}, share > 0: {(Lt[ct] > 0).mean():.3f}")
    print(f"   best LLR among a query's train candidates > 3: val {((np.where(cv, Lv, -99)).max(1) > 3).mean():.3f} test {((np.where(ct, Lt, -99)).max(1) > 3).mean():.3f}")
    print(f"   val R@10: no review term {rv(mv_):.4f} | train-split items removed {rv(np.where(cv, -1e9, mv_)):.4f}")
    def run(name, sv, st, hub=None, write=False):
        if hub:
            sv = inv_softmax(np.vstack([sv, st]), np.vstack([iv, it]), *hub)[:len(sv)]; st = inv_softmax(st, it, *hub)
        tt = top10(st, it)
        print(f"   {name:34s} val R@10 {rv(sv):.4f} | test: train items in top-10 {mem20[tt].sum(1).mean():.2f}, rank-1 is a train item {mem20[tt[:, 0]].mean():.3f}", flush=True)
        if write: write_submission(f"{DST}/2021190616_{name}.csv", qids, ids[tt].tolist())
    for lam in (0.25, 0.5, 1.0):   # one list: logit = meta / t + lam * LLR for train candidates
        sv, st = mv_ + t * lam * Lv, mt_ + t * lam * Lt
        run(f"tl_{base}_one_l{lam}", sv, st); run(f"tl_{base}_one_l{lam}_t2", sv, st, hub=(2.0, 0.5), write=True)
    for lam in (0.25, 0.5, 1.0):   # one list with the BM25 review score as well
        sv, st = mv_ + 0.5 * ZRv + t * lam * Lv, mt_ + 0.5 * ZRt + t * lam * Lt
        run(f"tl_{base}_one_b0.5_l{lam}", sv, st); run(f"tl_{base}_one_b0.5_l{lam}_t2", sv, st, hub=(2.0, 0.5), write=True)
    for lam in (0.25, 0.5, 1.0):   # two-case rule, time LLR added to the train side
        sv, st = merged(mv_ + 0.5 * ZRv + t * lam * Lv, mv_, cv, 0.5, t), merged(mt_ + 0.5 * ZRt + t * lam * Lt, mt_, ct, 0.5, t)
        run(f"tl_{base}_tc_b0.5_l{lam}", sv, st); run(f"tl_{base}_tc_b0.5_l{lam}_t2", sv, st, hub=(2.0, 0.5), write=True)
