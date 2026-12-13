"""Three checks on the m5a setting (CPU, about 2 min with the feature cache of prior_hub_variants.py):
1. does a gold item reach the top ten by CE alone / CE + hybrid, by its hybrid rank? other ways of adding the hybrid score
2. the val number "with hubness" depends on how the pooled test queries see the val items:
   pool A = test scored against all 20k memory items (val items are memory items for the test queries; used so far),
   pool B = test scored against the 18k train-split memory (val items are non-memory for every query; the clean one)
3. hubness strength per side (train items / other items); writes 2021190616_m9*.csv
usage (repo root): python src/probes/hub_val_pool_probe.py outputs/cache/feat26.pkl"""
import pickle, sys
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import Gate, lsm, two_case
from utils import load_data, train_val_split, write_submission

cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
mem = np.zeros(n, bool); mem[[pos[q["item_id"]] for q in tr]] = True
OUT = "outputs/aws_results/results_1212_0853/outputs"
T, V = np.load(f"{OUT}/cands/final_ce_test_scores.npz"), np.load(f"{OUT}/cands/final_ce_val_scores.npz")
it, iv = T["idx"], V["idx"]; gin = iv == gv[:, None]; hr = np.where(gin.any(1), gin.argmax(1) + 1, 9999)
cv, ct, hv_, ht_ = z(V["ce"]), z(T["ce"]), z(V["hyb"]), z(T["hyb"])
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open(sys.argv[1], "rb"))
rho = 1 - float(gin.any(1).mean())
rec = lambda s, e: float((top10(s, e) == gv[:, None]).any(1).mean())
W = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5}


def pipeline(mv, mt, t=None):
    t = t or round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem[iv], t)[gin].mean())), 1)
    kw = dict(t=t, w=W, cat_w=1.0, outside=5, rho=rho)
    sv, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
    s18, e18, d18, pr18 = two_case(mt, it, F18, p=.5, lcat=lct18, **kw); gate = Gate(dv, d18, float(Fv["mem"].mean()))
    sv = two_case(mv, iv, Fv, p=gate.posterior(dv, prv), lcat=lcv, **kw)[0]; st = two_case(mt, it, Ft, p=gate.posterior(dt, prt), lcat=lct, **kw)[0]
    s18 = two_case(mt, it, F18, p=gate.posterior(d18, pr18), lcat=lct18, **kw)[0]
    return t, sv, ev, st, et, s18, e18


print("== 1. gold in the top ten by its hybrid rank (the 100 candidates, no other step)")
def rk(s):
    return np.where(gin.any(1), (s > np.where(gin, s, -np.inf).max(1, keepdims=True)).sum(1) + 1, 9999)
rc, rm = rk(cv), rk(cv + hv_)
print(f"overall R@10: CE alone {np.mean(rc <= 10):.4f}, CE + hybrid {np.mean(rm <= 10):.4f}; corr(z CE, z hybrid) {np.corrcoef(cv.ravel(), hv_.ravel())[0, 1]:.3f}")
for lo, hi in ((1, 10), (11, 30), (31, 50), (51, 75), (76, 100)):
    b = (hr >= lo) & (hr <= hi)
    print(f"   hybrid rank {lo:3d}-{hi:3d}: n {b.sum():4d} | CE alone {np.mean(rc[b] <= 10):.3f} (median CE rank {np.median(rc[b]):.0f}) | CE + hybrid {np.mean(rm[b] <= 10):.3f}")
print("   other ways of adding the hybrid score: val R@10 without train items / two-case + gate (no hubness)")
for name, f in (("z (w 1, used)", lambda h: h), ("w 0.5", lambda h: .5 * h), ("w 1.5", lambda h: 1.5 * h), ("clip above 1", lambda h: np.minimum(h, 1)),
                ("clip below 0", lambda h: np.maximum(h, 0)), ("sqrt", lambda h: np.sign(h) * np.sqrt(np.abs(h))),
                ("-0.5 log rank", lambda h: -.5 * np.log(np.broadcast_to(np.arange(1, 101), h.shape))), ("CE alone", lambda h: 0 * h)):
    mv, mt = cv + f(hv_), ct + f(ht_); t, sv, ev = pipeline(mv, mt)[:3]
    print(f"   {name:16s} t {t} | {rec(np.where(mem[iv], -np.inf, mv), iv):.4f} | {rec(sv, ev):.4f}", flush=True)

print("\n== 2. val R@10 with hubness: pool A / pool B (rows tau, columns lam 0.25 0.5 0.75 1.0)")
t, sv, ev, st, et, s18, e18 = pipeline(cv + hv_, ct + ht_)
print(f"   without hubness {rec(sv, ev):.4f}")
for tau in (1.5, 2, 2.5, 3, 4, 6, 8):
    print(f"   tau {tau:4}: " + "   ".join(
        f"{rec(inv_softmax(np.vstack([sv, st]), np.vstack([ev, et]), n, tau, lam)[:len(sv)], ev):.4f} / "
        f"{rec(inv_softmax(np.vstack([sv, s18]), np.vstack([ev, e18]), n, tau, lam)[:len(sv)], ev):.4f}" for lam in (.25, .5, .75, 1.0)), flush=True)

print("\n== 3. hubness strength per side, val on pool B; test files")
def hub(s, idx, tau, la, lb, m):
    e = np.exp(s / tau - (s / tau).max()); col = np.bincount(idx.ravel(), weights=e.ravel(), minlength=n)
    return s / tau - np.where(m[idx], la, lb) * np.log(col[idx] + 1e-30)
ref = None
for tag, tau, la, lb in (("m5a", 2, .5, .5), ("m9a", 2, .25, .25), ("m9b", 2, .5, 0), ("m9c", 2, 1.0, 0), ("m9d", 2, 0, .5),
                         ("m9e", 2, .5, .25), ("m9f", 2, .75, .25), ("m9g", 1.2, .5, 0), ("m9h", 2, 0, 0)):
    h = hub(np.vstack([sv, s18]), np.vstack([ev, e18]), tau, la, lb, Fv["mem"])[:len(sv)]
    tt = top10(hub(st, et, tau, la, lb, Ft["mem"]), et); ref = tt if ref is None else ref
    u, c = np.unique(tt[:, 0], return_counts=True)
    if tag != "m5a":
        write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    print(f"   {tag} tau {tau} lam train items {la} other items {lb}: val {rec(h, ev):.4f} | test: train items in top-10 {Ft['mem'][tt].sum(1).mean():.2f}, "
          f"rank-1 shared {np.mean(np.isin(tt[:, 0], u[c > 1])):.3f}, top-10 overlap with m5a {np.mean([len(set(a) & set(b)) for a, b in zip(tt, ref)]):.2f}", flush=True)
