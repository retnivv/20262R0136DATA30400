"""Average of the two complete pipelines at the level of their final probabilities (CPU, about 12 min the first time).

  new  e5 bi-encoder + DAPT cross-encoder: outputs/cands/final_ce_e5_dapt_*, review encoder outputs/cands/rm_e5_emb.npz
  old  BERT bi-encoder + BERT cross-encoder: outputs/aws_results/results_1212_0853/outputs/cands/final_ce_*, review
       encoder outputs/rm/emb_rm_e5.npz (the file submitted as m5a_rme5)
Each pipeline runs the two-case rule with the best settings (as src/final_fuse.py with BEST of run_final.sh) over its
own candidates; its score / temperature is the log of a probability over its candidates (+ the outside train items).
For a query, over the union of the two candidate lists (an item a pipeline does not list has probability 0 there):
  p = (1 - c) p_new + c p_old,   score = t_new log p   ->  hubness reduction (inverted softmax) as in the pipeline.
Val = queries without a memory item, so val R@10 shows the non-memory side only (hubness column: pool = val + test).
Run from the repo root: python src/probes/pipeline_ensemble.py tag:c[:tau:lam] [tag:c[:tau:lam] ...]
Writes outputs/submissions/2021190616_<tag>.csv; the per-pipeline probabilities are cached in outputs/cache/pipe_*.npz.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import CatalogTime, FieldModel, Gate, TimeModel, lsm, memory_features, review_times, two_case
from utils import load_data, train_val_split, write_submission

PIPES = {"new": ("outputs", "final_ce_e5_dapt", "outputs/cands/rm_e5_emb.npz"),
         "old": ("outputs/aws_results/results_1212_0853/outputs", "final_ce", "outputs/rm/emb_rm_e5.npz")}
W = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}; CAT_W, OUTSIDE = 1.0, 5
t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]


def pipeline(out_dir, scores, dense):
    """(val prob, val items, test prob, test items, temperature) of one pipeline; the lines of fuse_grid.py"""
    T, V = np.load(f"{out_dir}/cands/{scores}_test_scores.npz"), np.load(f"{out_dir}/cands/{scores}_val_scores.npz")
    it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
    tm = TimeModel(review_times(full), review_times(tr), "mix"); fms = {f: FieldModel(f, tr) for f in ("help", "len", "ver")}
    mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]
    t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem_tr[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
    row = {q["query_id"]: i for i, q in enumerate(full)}; keep = np.array([row[q["query_id"]] for q in tr])
    Z = np.load(dense); e = {k: (Z[k + "_emb"], Z[k + "_own"]) for k in ("val", "test", "full")}
    cnt = np.bincount(e["full"][1]); start = np.cumsum(cnt) - cnt
    e["tr"] = (e["full"][0][np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])], np.repeat(np.arange(len(keep)), cnt[keep]))
    dn = lambda q, m: [(*e[q], *e[m])]
    Fv = memory_features(va, tr, iv, pos, n, tm, fms, 100, dn("val", "tr"))
    Ft = memory_features(test, full, it, pos, n, tm, fms, 100, dn("test", "full"))
    F18 = memory_features(test, tr, it, pos, n, tm, fms, 100, dn("test", "tr"))
    ct = CatalogTime(cat); ct.fit("tr", tr, pos); ct.fit("full", full, pos)
    lcv, lct, lct18 = ct.llr("tr", va, iv), ct.llr("full", test, it), ct.llr("tr", test, it)
    kw = dict(t=t, w=W, cat_w=CAT_W, outside=OUTSIDE, rho=rho)
    sv, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
    d18, pr18 = two_case(mt, it, F18, lcat=lct18, **kw)[2:]; gate = Gate(dv, d18, float(Fv["mem"].mean()))
    sv = two_case(mv, iv, Fv, p=gate.posterior(dv, prv), lcat=lcv, **kw)[0]; st = two_case(mt, it, Ft, p=gate.posterior(dt, prt), lcat=lct, **kw)[0]
    return np.exp(sv / t), ev, np.exp(st / t), et, t


P = {}
os.makedirs("outputs/cache", exist_ok=True)
for name, args in PIPES.items():
    f = f"outputs/cache/pipe_{name}.npz"
    if not os.path.exists(f):
        pv, ev, pt, et, t = pipeline(*args)
        np.savez(f, pv=pv.astype(np.float32), ev=ev, pt=pt.astype(np.float32), et=et, t=t)
        print(f"{name}: computed ({time.time() - t0:.0f}s)", flush=True)
    P[name] = dict(np.load(f))
    r = lambda p, e: float((top10(p, e) == gv[:, None]).any(1).mean())
    print(f"{name}: temperature {float(P[name]['t'])}, width {P[name]['et'].shape[1]}, val R@10 alone {r(P[name]['pv'], P[name]['ev']):.4f}, "
          f"probability mass per query val {P[name]['pv'].sum(1).mean():.3f} test {P[name]['pt'].sum(1).mean():.3f}")


def union(ea, pa, eb, pb):
    """per query: the items of both lists, each with its two probabilities (0 where not listed); padded with p = 0"""
    rows = []
    for i in range(len(ea)):
        d = {}
        for j, it in enumerate(ea[i].tolist()):
            d[it] = [d.get(it, [0, 0])[0] + pa[i, j], 0.0]
        for j, it in enumerate(eb[i].tolist()):
            d.setdefault(it, [0.0, 0.0])[1] += pb[i, j]
        rows.append(d)
    width = max(len(d) for d in rows)
    idx = np.zeros((len(rows), width), np.int64); A = np.zeros((len(rows), width)); B = np.zeros((len(rows), width))
    for i, d in enumerate(rows):
        k = len(d); idx[i, :k] = list(d); v = np.array(list(d.values())); A[i, :k], B[i, :k] = v[:, 0], v[:, 1]
    return idx, A, B


uv, Av, Bv = union(P["new"]["ev"], P["new"]["pv"], P["old"]["ev"], P["old"]["pv"])
ut, At, Bt = union(P["new"]["et"], P["new"]["pt"], P["old"]["et"], P["old"]["pt"])
wd = max(uv.shape[1], ut.shape[1]); pad = lambda x: np.pad(x, ((0, 0), (0, wd - x.shape[1])))   # same width for the common pool
uv, Av, Bv, ut, At, Bt = (pad(x) for x in (uv, Av, Bv, ut, At, Bt))
t = float(P["new"]["t"])
gold = lambda idx: float((idx == gv[:, None]).any(1).mean())
print(f"union width val {uv.shape[1]} test {ut.shape[1]}; gold in the list (val): new {gold(P['new']['ev']):.4f} old {gold(P['old']['ev']):.4f} union {gold(uv):.4f}")
is_train = np.isin(ids, [q["item_id"] for q in full])
with np.errstate(divide="ignore"):
    for spec in sys.argv[1:]:
        tag, c, tau, lam = (spec.split(":") + ["2", "0.5"])[:4]; c, tau, lam = float(c), float(tau), float(lam)
        sv, st = t * np.log((1 - c) * Av + c * Bv), t * np.log((1 - c) * At + c * Bt)
        rv = lambda s: float((top10(s, uv) == gv[:, None]).any(1).mean())
        hv = inv_softmax(np.vstack([sv, st]), np.vstack([uv, ut]), n, tau, lam)[:len(sv)]
        tt = top10(inv_softmax(st, ut, n, tau, lam), ut)
        assert all(len(set(r)) == 10 for r in tt.tolist())
        if tag != "-":
            write_submission(f"outputs/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
        print(f"{tag:6s} c {c:g} hub {tau:g}:{lam:g} | val R@10 {rv(sv):.4f} hub {rv(hv):.4f} | test rank-1 train {is_train[tt[:, 0]].mean():.3f}, "
              f"train items in top-10 {is_train[tt].sum(1).mean():.2f}", flush=True)
