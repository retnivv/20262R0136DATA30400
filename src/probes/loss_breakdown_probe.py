"""Where does the m5a setting still lose, and do catalog -> review-field priors (like the time prior) help?
Run from the repo root. Val gold only; the test side is used unlabelled exactly as in fuse_grid.py."""
import sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import CatalogTime, FieldModel, Gate, TimeModel, lsm, memory_features, review_times, two_case
from utils import load_data, train_val_split

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
T, V = np.load(f"{OUT}/cands/{SC}_test_scores.npz"), np.load(f"{OUT}/cands/{SC}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
tm = TimeModel(review_times(full), review_times(tr), "mix"); fms = {f: FieldModel(f, tr) for f in ("help", "len", "ver", "rate")}
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]
t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem_tr[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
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
print(f"temperature {t}, rho {rho:.4f}; features ready ({time.time() - t0:.0f}s)", flush=True)
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)


def run(a, b, c, oracle=False):
    sv, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=a, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=b, **kw)
    d18 = two_case(mt, it, F18, lcat=c, **kw)[2]; gate = Gate(dv, d18, float(Fv["mem"].mean()))
    pv, pt = gate.posterior(dv, prv), gate.posterior(dt, prt)
    if oracle:
        pv = np.full_like(pv, 1e-6)
    sv, st = two_case(mv, iv, Fv, p=pv, lcat=a, **kw)[0], two_case(mt, it, Ft, p=pt, lcat=b, **kw)[0]
    H = inv_softmax(np.vstack([sv, st]), np.vstack([ev, et]), n, 2.0, 0.5)
    return sv, ev, H[:len(sv)], H[len(sv):], et, gate, dv, d18, pv, pt


rec = lambda s, ev: float((top10(s, ev) == gv[:, None]).any(1).mean())
sv, ev, hv, ht, et, gate, dv, d18, pv, pt = run(lcv, lct, lct18)
print(f"\n== A. baseline (m5a setting): val R@10 {rec(sv, ev):.4f}, with hubness {rec(hv, ev):.4f}")
so = run(lcv, lct, lct18, oracle=True)
print(f"   oracle gate (val p -> 0): val R@10 {rec(so[0], so[1]):.4f}, with hubness {rec(so[2], so[1]):.4f}")
o = np.argsort(-hv, 1); ranked = np.take_along_axis(ev, o, 1); hit = ranked == gv[:, None]
rk = np.where(hit.any(1), hit.argmax(1) + 1, 9999)
for lo, hi, name in ((1, 1, "rank 1"), (2, 10, "2-10"), (11, 30, "11-30"), (31, 9998, "31+ (in candidates)"), (9999, 9999, "not in candidates")):
    print(f"   gold {name:22s} {np.mean((rk >= lo) & (rk <= hi)):.4f}")
miss = np.where((rk > 10) & (rk < 9999))[0]
memr = Fv["mem"][ranked]
above_tr = np.array([memr[i, :rk[i] - 1].sum() for i in miss]); above_all = rk[miss] - 1
print(f"   gold at 11+ ({len(miss)} queries): items above gold = {above_all.mean():.1f}, of them train items {above_tr.mean():.1f}; "
      f"would be top-10 without train items above: {np.mean(above_all - above_tr < 10):.3f}")
print(f"   rank-1 is a train item: val {Fv['mem'][ranked[:, 0]].mean():.3f}; train items in top-10: val {memr[:, :10].sum(1).mean():.2f}")
tt = top10(ht, et)
print(f"   rank-1 is a train item: test {Ft['mem'][tt[:, 0]].mean():.3f}; train items in top-10: test {Ft['mem'][tt].sum(1).mean():.2f}")
u, c = np.unique(tt[:, 0], return_counts=True)
print(f"   test rank-1 shared with another test query: {np.mean(np.isin(tt[:, 0], u[c > 1])):.4f}; distinct rank-1 items {len(u)} / {len(tt)}; "
      f"among train rank-1 {np.mean(np.isin(tt[:, 0], u[c > 1])[Ft['mem'][tt[:, 0]]]):.4f}, other {np.mean(np.isin(tt[:, 0], u[c > 1])[~Ft['mem'][tt[:, 0]]]):.4f}")
r = gate.ratio(np.sort(d18))
print(f"   gate: lowest density ratio {r.min():.3f} -> share of memory queries in test (18k memory) >= {1 - r.min():.3f}; "
      f"mean p_q val {pv.mean():.3f} test {pt.mean():.3f}")
# by confidence: where does the val loss sit?
conf = np.sort(hv, 1)[:, -1] - np.sort(hv, 1)[:, -2]
for q0, q1 in ((0, .25), (.25, .5), (.5, .75), (.75, 1)):
    m = (conf >= np.quantile(conf, q0)) & (conf <= np.quantile(conf, q1))
    print(f"   margin quartile {q0:.2f}-{q1:.2f}: val R@10 {np.mean(rk[m] <= 10):.3f} R@1 {np.mean(rk[m] == 1):.3f}")
nt = np.array([sum(len(x["text"].split()) for x in q["reviews"]) for q in va])
for q0, q1 in ((0, .25), (.25, .5), (.5, .75), (.75, 1)):
    m = (nt >= np.quantile(nt, q0)) & (nt <= np.quantile(nt, q1))
    print(f"   query words quartile {q0:.2f}-{q1:.2f} ({int(np.quantile(nt, q0))}-{int(np.quantile(nt, q1))} words): val R@10 {np.mean(rk[m] <= 10):.3f}, in candidates {np.mean(rk[m] < 9999):.3f}")

print("\n== B. catalog text -> other review fields (ridge), used like the time prior on the non-train side", flush=True)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
STAT = {"help": lambda q: np.mean([np.log1p(x["helpful_vote"]) for x in q["reviews"]]),
        "len": lambda q: np.mean([np.log1p(len(x["text"].split())) for x in q["reviews"]]),
        "rate": lambda q: np.mean([x["rating"] for x in q["reviews"]]),
        "ver": lambda q: np.mean([float(x["verified_purchase"]) for x in q["reviews"]])}


def logd(sample, ed):
    h = np.histogram(np.clip(sample, ed[0], ed[-1]), ed)[0] + 0.5
    h = np.convolve(h, [.1, .2, .4, .2, .1], mode="same")
    return np.log(h / h.sum())


def fit(name, src):
    f = STAT[name]; im = np.array([pos[q["item_id"]] for q in src]); y = np.array([f(q) for q in src]); oof = np.zeros(len(src))
    for a, b in KFold(5, shuffle=True, random_state=42).split(im):
        oof[b] = Ridge(alpha=1.0).fit(ct.X[im[a]], y[a]).predict(ct.X[im[b]])
    pred = Ridge(alpha=1.0).fit(ct.X[im], y).predict(ct.X)
    res, null = y - oof, y - np.random.default_rng(0).permutation(oof)
    ed = np.linspace(np.quantile(null, .001), np.quantile(null, .999), 61)
    return pred, logd(res, ed), logd(null, ed), ed, 1 - res.var() / y.var()


def llr(name, m, queries, idx):
    pred, l1, l0, ed, _ = m
    d = np.array([STAT[name](q) for q in queries])[:, None] - pred[idx]
    b = np.clip(((d - ed[0]) / (ed[1] - ed[0])).astype(int), 0, len(l1) - 1)
    return l1[b] - l0[b]


extra = {}
for name in STAT:
    m18, m20 = fit(name, tr), fit(name, full)
    extra[name] = (llr(name, m18, va, iv), llr(name, m20, test, it), llr(name, m18, test, it))
    g = extra[name][0][gin]
    print(f"{name:5s} ridge OOF R2 {m18[4]:.3f}; mean LLR at val gold {g.mean():+.3f}, at other candidates {extra[name][0][~gin].mean():+.3f}", flush=True)
    for wt in (0.5, 1.0):
        x = run(lcv + wt * extra[name][0], lct + wt * extra[name][1], lct18 + wt * extra[name][2])
        print(f"      weight {wt}: val R@10 {rec(x[0], x[1]):.4f}, with hubness {rec(x[2], x[1]):.4f}", flush=True)
for combo, wt in ((("help", "len"), .5), (("help", "len", "rate", "ver"), .5), (("help", "len", "rate", "ver"), 1.0)):
    a = [lcv, lct, lct18]
    for name in combo:
        a = [a[i] + wt * extra[name][i] for i in range(3)]
    x = run(*a)
    print(f"{'+'.join(combo)} weight {wt}: val R@10 {rec(x[0], x[1]):.4f}, with hubness {rec(x[2], x[1]):.4f}", flush=True)
print(f"done ({time.time() - t0:.0f}s)")
