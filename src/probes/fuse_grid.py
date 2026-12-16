# Several settings of the two-case rule in one run (features are computed once). CPU, about 10 min.
# The same functions as src/final_fuse.py --rule two_case with --time_model mix; every setting corresponds to
# final_fuse.py arguments (printed). Hubness tau 2, lam 0.5. Writes outputs/submissions/<id>_<tag>.csv.
# usage (repo root): python src/probes/fuse_grid.py SCORES OUT_DIR [--dense emb1.npz emb2.npz ...] --set tag:key=val,key=val ...
#   keys: zr, zd, time, help, len, ver, rate (weights), cat (catalog time prior), gate (none|const|mass), out (outside), p,
#         tau, lam (hubness reduction; default 2, 0.5), alt (another <name>_{val,test}_scores.npz over the SAME candidates,
#         e.g. an ensemble written by src/probes/ce_union_ensemble.py; its temperature is fitted on val like the pipeline's)
#   --dense: chunk-vector caches written by src/probes/review_dense_probe.py --emb_cache (review bi-encoders)
#   --cat_pred: predicted review time of every catalog item from src/probes/cat_time_models.py (a model fitted on the
#               train-split items; its residuals on the val items give the densities) instead of the built-in ridge
import argparse, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import CatalogTime, FieldModel, Gate, TimeModel, lsm, memory_features, review_times, two_case
from utils import load_data, train_val_split, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("scores"); ap.add_argument("out_dir"); ap.add_argument("--dense", nargs="*", default=[]); ap.add_argument("--set", nargs="+", required=True); ap.add_argument("--cat_pred", default=None)
ap.add_argument("--student_id", default="2021190616"); ap.add_argument("--data_dir", default="data")
A = ap.parse_args(); t0 = time.time()
cat, full, test = load_data(A.data_dir); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
T, V = np.load(f"{A.out_dir}/cands/{A.scores}_test_scores.npz"), np.load(f"{A.out_dir}/cands/{A.scores}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
tm = TimeModel(review_times(full), review_times(tr), "mix"); fms = {f: FieldModel(f, tr) for f in ("help", "len", "ver", "rate")}
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]
t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem_tr[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
E = []  # per encoder: chunk vectors of val / test / all train review sets (+ the train split cut out of the latter)
row = {q["query_id"]: i for i, q in enumerate(full)}; keep = np.array([row[q["query_id"]] for q in tr])
for f in A.dense:
    Z = np.load(f); e = {k: (Z[k + "_emb"], Z[k + "_own"]) for k in ("val", "test", "full")}
    cnt = np.bincount(e["full"][1]); start = np.cumsum(cnt) - cnt
    e["tr"] = (e["full"][0][np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])], np.repeat(np.arange(len(keep)), cnt[keep]))
    E.append(e)
dn = lambda q, m: [(*e[q], *e[m]) for e in E] or None
Fv = memory_features(va, tr, iv, pos, n, tm, fms, 100, dn("val", "tr"))
Ft = memory_features(test, full, it, pos, n, tm, fms, 100, dn("test", "full"))
F18 = memory_features(test, tr, it, pos, n, tm, fms, 100, dn("test", "tr"))
if A.cat_pred:
    ct = object.__new__(CatalogTime); ct.ed = np.arange(-26, 26.01, 0.25); pred = np.load(A.cat_pred)["pred"].astype(float)
    yv = np.median(review_times(va), 1); null = (yv[:, None] - pred[np.random.default_rng(0).integers(0, n, (len(va), 50))]).ravel()
    ct.fits = {k: (pred, ct._logd(yv - pred[gv]), ct._logd(null)) for k in ("tr", "full")}
else:
    ct = CatalogTime(cat); ct.fit("tr", tr, pos); ct.fit("full", full, pos)
lcv, lct, lct18 = ct.llr("tr", va, iv), ct.llr("full", test, it), ct.llr("tr", test, it)
print(f"{A.scores}: temperature {t}, rho {rho:.4f}, dense encoders {len(E)}; features ready ({time.time() - t0:.0f}s)", flush=True)
M = {A.scores: (mt, mv, t)}
def meta_of(name):
    if name not in M:
        T2, V2 = np.load(f"{A.out_dir}/cands/{name}_test_scores.npz"), np.load(f"{A.out_dir}/cands/{name}_val_scores.npz")
        assert (T2["idx"] == it).all() and (V2["idx"] == iv).all(), "alt scores must use the same candidates"
        a, b = z(T2["ce"]) + float(T2["w"]) * z(T2["hyb"]), z(V2["ce"]) + float(V2["w"]) * z(V2["hyb"])
        M[name] = (a, b, round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(b, ~mem_tr[iv], t)[gin].mean())), 1))
    return M[name]
for spec in A.set:
    tag, _, kv = spec.partition(":"); c = dict(x.split("=") for x in kv.split(",") if x)
    mt, mv, t = meta_of(c.get("alt", A.scores)); tau, lam = float(c.get("tau", 2)), float(c.get("lam", .5))
    w = {k: float(c.get(k, d)) for k, d in (("zr", .5), ("zd", 0), ("time", .5), ("help", 0), ("len", 0), ("ver", 0), ("rate", 0))}
    kw = dict(t=t, w=w, cat_w=float(c.get("cat", 0)), outside=int(c.get("out", 0)), rho=rho); p = float(c.get("p", .5)); g = c.get("gate", "none")
    sv, ev, dv, prv = two_case(mv, iv, Fv, p=p, lcat=lcv, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=p, lcat=lct, **kw)
    info = f"p {p}"
    if g != "none":
        d18, pr18 = two_case(mt, it, F18, lcat=lct18, **kw)[2:]; gate = Gate(dv, d18, float(Fv["mem"].mean()))
        prior = (lambda pr, F: pr) if g == "mass" else (lambda pr, F: np.full(len(pr), F["mem"].mean()))
        pv, pt = gate.posterior(dv, prior(prv, Fv)), gate.posterior(dt, prior(prt, Ft))
        sv, st = two_case(mv, iv, Fv, p=pv, lcat=lcv, **kw)[0], two_case(mt, it, Ft, p=pt, lcat=lct, **kw)[0]
        info = f"gate {g}: mean p_q val {pv.mean():.3f} test {pt.mean():.3f}"
    rv = lambda s: float((top10(s, ev) == gv[:, None]).any(1).mean())
    hv = inv_softmax(np.vstack([sv, st]), np.vstack([ev, et]), n, tau, lam)[:len(sv)]; tt = top10(inv_softmax(st, et, n, tau, lam), et)
    write_submission(f"{A.out_dir}/submissions/{A.student_id}_{tag}.csv", qids, ids[tt].tolist())
    print(f"{tag:10s} {str({k: v for k, v in w.items() if v}):62s} cat {kw['cat_w']} out {kw['outside']} t {t} hub {tau:g}:{lam:g} {c.get('alt', '')} | val R@10 {rv(sv):.4f} hub {rv(hv):.4f} | "
          f"test rank-1 train {Ft['mem'][tt[:, 0]].mean():.3f}, train items in top-10 {Ft['mem'][tt].sum(1).mean():.2f} | {info}", flush=True)
