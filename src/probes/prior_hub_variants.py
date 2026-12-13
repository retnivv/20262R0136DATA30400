"""m5a setting with (a) a larger assumed share of memory queries and (b) other hubness settings.
Run from the repo root. Writes new files only (2021190616_m8*.csv)."""
import os, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import CatalogTime, FieldModel, Gate, TimeModel, lsm, lse, memory_features, review_times, two_case
from utils import load_data, train_val_split, write_submission

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time()
SCR = "outputs/cache/"; os.makedirs(SCR, exist_ok=True)
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
T, V = np.load(f"{OUT}/cands/{SC}_test_scores.npz"), np.load(f"{OUT}/cands/{SC}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]
t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem_tr[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
cache = SCR + "feat26.pkl"
if os.path.exists(cache):
    Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open(cache, "rb"))
else:
    tm = TimeModel(review_times(full), review_times(tr), "mix"); fms = {f: FieldModel(f, tr) for f in ("help", "len", "ver", "rate")}
    row = {q["query_id"]: i for i, q in enumerate(full)}; keep = np.array([row[q["query_id"]] for q in tr])
    Z = np.load("outputs/rm/emb_rm_base.npz"); e = {k: (Z[k + "_emb"], Z[k + "_own"]) for k in ("val", "test", "full")}
    cnt = np.bincount(e["full"][1]); start = np.cumsum(cnt) - cnt
    e["tr"] = (e["full"][0][np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])], np.repeat(np.arange(len(keep)), cnt[keep]))
    dn = lambda q, m: [(*e[q], *e[m])]
    Fv = memory_features(va, tr, iv, pos, n, tm, fms, 100, dn("val", "tr"))
    Ft = memory_features(test, full, it, pos, n, tm, fms, 100, dn("test", "full"))
    F18 = memory_features(test, tr, it, pos, n, tm, fms, 100, dn("test", "tr"))
    ct = CatalogTime(cat); ct.fit("tr", tr, pos); ct.fit("full", full, pos)
    lcv, lct, lct18 = ct.llr("tr", va, iv), ct.llr("full", test, it), ct.llr("tr", test, it)
    pickle.dump((Fv, Ft, F18, lcv, lct, lct18), open(cache, "wb"), protocol=4)
print(f"temperature {t}, rho {rho:.4f}; features ready ({time.time() - t0:.0f}s)", flush=True)
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)
sv0, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st0, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
d18 = two_case(mt, it, F18, lcat=lct18, **kw)[2]

print("\n== share of memory queries: test (vs the 18k train-split memory) against val as the no-memory sample")
for q in (.02, .05, .1, .2, .3, .4, .5, .7):
    d = np.quantile(dv, q)
    print(f"   D below the val {q:.0%} point: test share {np.mean(d18 <= d):.4f} -> ratio {np.mean(d18 <= d) / q:.3f}")
for q in (.5, .7, .9, .95, .99):
    d = np.quantile(dv, q)
    print(f"   D above the val {q:.0%} point: test share {np.mean(d18 > d):.4f} (val {1 - q:.2f})")


def hub(s, idx, tau, lam, iters=1):
    L = s / tau
    for _ in range(iters):
        L = L - lse(L)                      # every query spreads a total mass of 1
        col = np.bincount(idx.ravel(), weights=np.exp(L).ravel(), minlength=n)
        L = L - lam * np.log(col[idx] + 1e-30)
    return L


def run(tag, x=None, tau=2.0, lam=0.5, iters=0):
    pi = float(Fv["mem"].mean()) if x is None else 0.9 * x
    k = 1.0 if x is None else (x / (1 - x)) / (0.4 / 0.6)
    gate = Gate(dv, d18, pi); sc = lambda pr: k * pr / (k * pr + 1 - pr)
    pv, pt = gate.posterior(dv, sc(prv)), gate.posterior(dt, sc(prt))
    sv, st = two_case(mv, iv, Fv, p=pv, lcat=lcv, **kw)[0], two_case(mt, it, Ft, p=pt, lcat=lct, **kw)[0]
    S, I = np.vstack([sv, st]), np.vstack([ev, et])
    H = inv_softmax(S, I, n, tau, lam) if iters == 0 else hub(S, I, tau, lam, iters)
    hv = H[:len(sv)]
    ht = (inv_softmax(st, et, n, tau, lam) if iters == 0 else hub(st, et, tau, lam, iters))
    tt = top10(ht, et); rec = lambda s: float((top10(s, ev) == gv[:, None]).any(1).mean())
    u, c = np.unique(tt[:, 0], return_counts=True)
    write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    print(f"{tag:5s} share {x} tau {tau} lam {lam} iters {iters} | val R@10 {rec(sv):.4f} hub {rec(hv):.4f} | mean p_q val {pv.mean():.3f} test {pt.mean():.3f} | "
          f"test rank-1 train {Ft['mem'][tt[:, 0]].mean():.3f}, train in top-10 {Ft['mem'][tt].sum(1).mean():.2f}, rank-1 shared {np.mean(np.isin(tt[:, 0], u[c > 1])):.3f}", flush=True)
    return tt


base = run("m8chk")                                   # must equal m5a
ref = np.array([r.strip().split(",")[1:] for r in open(f"{OUT}/submissions/2021190616_m5a.csv", encoding="utf-8").read().strip().split("\n")[1:]])
print("   m8chk equals m5a:", bool((ids[base] == ref).all()))
for tag, a in (("m8a", dict(x=.5)), ("m8b", dict(x=.6)), ("m8c", dict(x=.7)),
               ("m8d", dict(tau=1.2, lam=.5)), ("m8e", dict(tau=2.0, lam=.75)), ("m8f", dict(tau=1.2, lam=.5, iters=3)),
               ("m8g", dict(x=.5, tau=1.2, lam=.5))):
    tt = run(tag, **a)
    print(f"      top-10 overlap with m5a {np.mean([len(set(a_) & set(b_)) for a_, b_ in zip(tt, base)]):.2f}, same rank-1 {np.mean(tt[:, 0] == base[:, 0]):.3f}")
print(f"done ({time.time() - t0:.0f}s)")
