"""Score propagation over the item graph (src/probes/graph_smooth_probe.py) inside the full m5a pipeline.

meta' = meta + b A meta, where A averages meta over the k nearest candidates of a candidate by TF-IDF cosine of
title + store + features (weights = cosine, rows sum to 1; a GNN layer without learned weights). Then everything as
m5a: two-case rule, gate, inverted softmax (tau 2, lam 0.5). The temperature is refitted on val as the pipeline does.
  edges "all"   between any two of the 100 candidates
  edges "side"  only between two train candidates or two non-train candidates (the two lists of the two-case rule)
Val holds no memory query, so val R@10 measures the non-memory side only, without hubness reduction (F46).
Run from the repo root: python src/probes/graph_final_probe.py   (needs outputs/cache/feat26.pkl)
Writes new files only (2021190616_m12*.csv)."""
import pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import Gate, lsm, two_case
from utils import load_data, train_val_split, write_submission

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
T, V = np.load(f"{OUT}/cands/{SC}_test_scores.npz"), np.load(f"{OUT}/cands/{SC}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]; rho = 1 - float(gin.any(1).mean())
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
pi0 = float(Fv["mem"].mean())

from sklearn.feature_extraction.text import TfidfVectorizer
txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(txt).astype(np.float32).tocsr()
KS = (20, 50)


def propagate(idx, m, mem):
    """A m for every (k, edges): {(k, 'all' | 'side'): (nq, 100)}"""
    out = {(k, e): np.zeros_like(m) for k in KS for e in ("all", "side")}
    for q in range(len(idx)):
        C = (Y[idx[q]] @ Y[idx[q]].T).toarray(); np.fill_diagonal(C, 0)
        mq = mem[idx[q]]; same = mq[:, None] == mq[None, :]
        for e, M in (("all", C), ("side", C * same)):
            srt = np.sort(M, 1)
            for k in KS:
                A = np.where(M >= np.maximum(srt[:, -k][:, None], 1e-9), M, 0)
                out[(k, e)][q] = (A @ m[q]) / np.maximum(A.sum(1), 1e-9)
    return out


Pv = propagate(iv, mv, Fv["mem"]); print(f"val propagated ({time.time() - t0:.0f}s)", flush=True)
Pt = propagate(it, mt, Ft["mem"]); print(f"test propagated ({time.time() - t0:.0f}s)", flush=True)
ref = np.array([r.strip().split(",")[1:] for r in open(f"{OUT}/submissions/2021190616_m5a.csv", encoding="utf-8").read().strip().split("\n")[1:]])
ref_i = np.vectorize(pos.get)(ref)
rng = np.random.default_rng(42); B = rng.integers(0, len(va), (5000, len(va)))


def run(tag, sv_in, st_in, note, base=None):
    t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(sv_in, ~mem_tr[iv], t)[gin].mean())), 1)
    kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)
    _, ev, dv, prv = two_case(sv_in, iv, Fv, p=.5, lcat=lcv, **kw); _, et, dt, prt = two_case(st_in, it, Ft, p=.5, lcat=lct, **kw)
    d18 = two_case(st_in, it, F18, lcat=lct18, **kw)[2]
    g = Gate(dv, d18, pi0); col = lambda p: np.clip(np.asarray(p, float).reshape(-1, 1), 1e-12, 1 - 1e-12)
    sv = two_case(sv_in, iv, Fv, p=col(g.posterior(dv, prv)), lcat=lcv, **kw)[0]
    st = two_case(st_in, it, Ft, p=col(g.posterior(dt, prt)), lcat=lct, **kw)[0]
    hv = (top10(sv, ev) == gv[:, None]).any(1).astype(float)
    tt = top10(inv_softmax(st, et, n, 2.0, 0.5), et)
    write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    ov = np.mean([len(set(a) & set(b)) for a, b in zip(tt, ref_i)])
    ci = ""
    if base is not None:
        d = (hv - base)[B].mean(1) * 100
        ci = f" ({100 * (hv - base).mean():+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}])"
    print(f"{tag:5s} {note:34s} t {t} | val R@10 (non-memory, no hub) {hv.mean():.4f}{ci} | train in test top-10 "
          f"{Ft['mem'][tt].sum(1).mean():.2f} | vs m5a: overlap {ov:.2f}/10, same rank-1 {np.mean(tt[:, 0] == ref_i[:, 0]):.3f}", flush=True)
    return hv, tt


base, tt = run("m12r", mv, mt, "no graph term (m5a)")
print("   equals m5a:", bool((ids[tt] == ref).all()))
i = 0
for k in KS:
    for e in ("side", "all"):
        for b in (0.5, 1.0, 1.5):
            run("m12" + "abcdefghijkl"[i], mv + b * Pv[(k, e)], mt + b * Pt[(k, e)], f"kNN {k}, edges {e}, b {b}", base); i += 1
print(f"done ({time.time() - t0:.0f}s)")
