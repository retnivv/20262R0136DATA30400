"""Where does the val gain of the trained GNN come from inside the pipeline? (follow-up of gnn_rerank_probe.py)

On the ranking without train items the cross-fitted GNN gains +0.55; inside the full pipeline its centred correction
gains +1.55 and puts fewer train items into the test top-10 (2.03 against 2.29). Val holds no memory query, so any
change that moves the balance towards the non-train list looks like a gain on val (F46 again).
This check separates the two effects with the saved corrections (outputs/cache/gnn_delta.npz, no retraining):
  centred     mean 0 over the non-train candidates of a query (= m13c / m13d)
  same mass   shifted per query so that the total softmax mass of the non-train list is what it was
              (logsumexp of meta / t over the non-train candidates unchanged, t = 1.2 fixed): the prior mass of the
              train side, the gate statistic and p stay as in m5a; only the order and the sharpness inside the
              non-train list change
  order only  the non-train candidates keep the old scores, handed out in the new order: nothing but the order changes
Run from the repo root: python src/probes/gnn_pipeline_check.py     (after gnn_rerank_probe.py)
Writes new files only (2021190616_m13e..h.csv)."""
import pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import Gate, lsm, two_case
from utils import load_data, train_val_split, write_submission

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time(); TT = 1.2
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]; nq = len(va)
T, V = np.load(f"{OUT}/cands/{SC}_test_scores.npz"), np.load(f"{OUT}/cands/{SC}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]; rho = 1 - float(gin.any(1).mean())
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
pi0 = float(Fv["mem"].mean()); maskv, maskt = ~Fv["mem"][iv], ~Fv["mem"][it]
D = np.load("outputs/cache/gnn_delta.npz")
ref = np.array([r.strip().split(",")[1:] for r in open(f"{OUT}/submissions/2021190616_m5a.csv", encoding="utf-8").read().strip().split("\n")[1:]])
ref_i = np.vectorize(pos.get)(ref); rng = np.random.default_rng(42)


def lse(x, mask):
    x = np.where(mask, x, -np.inf); m = x.max(1, keepdims=True); m = np.where(np.isfinite(m), m, 0)
    return m + np.log(np.exp(x - m).sum(1, keepdims=True) + 1e-30)


def centred(m, d, mask):
    return m + np.where(mask, d - (d * mask).sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1), 0)


def same_mass(m, d, mask):
    return m + np.where(mask, d - TT * (lse((m + d) / TT, mask) - lse(m / TT, mask)), 0)


def order_only(m, d, mask):
    new = np.where(mask, m + d, -np.inf); old = np.where(mask, m, -np.inf)
    rank = np.argsort(np.argsort(-new, 1, kind="stable"), 1, kind="stable")          # new rank of every candidate
    return np.where(mask, np.take_along_axis(-np.sort(-old, 1), rank, 1), m)


def ci(a, b):
    d = b - a; bs = d[rng.integers(0, nq, (5000, nq))].mean(1) * 100
    return f"{a.mean():.4f} -> {b.mean():.4f} ({100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}])"


def run(tag, sv_in, st_in, note, base=None, t=None):
    t = t or round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(sv_in, ~mem_tr[iv], t)[gin].mean())), 1)
    kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)
    _, ev, dv, prv = two_case(sv_in, iv, Fv, p=.5, lcat=lcv, **kw); _, et, dt, prt = two_case(st_in, it, Ft, p=.5, lcat=lct, **kw)
    d18 = two_case(st_in, it, F18, lcat=lct18, **kw)[2]
    g = Gate(dv, d18, pi0); col = lambda p: np.clip(np.asarray(p, float).reshape(-1, 1), 1e-12, 1 - 1e-12)
    pv, pt = g.posterior(dv, prv), g.posterior(dt, prt)
    sv = two_case(sv_in, iv, Fv, p=col(pv), lcat=lcv, **kw)[0]; st = two_case(st_in, it, Ft, p=col(pt), lcat=lct, **kw)[0]
    hv = (top10(sv, ev) == gv[:, None]).any(1).astype(float); tv = top10(sv, ev)
    tt = top10(inv_softmax(st, et, n, 2.0, 0.5), et)
    if tag:
        write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    ov = np.mean([len(set(a) & set(b)) for a, b in zip(tt, ref_i)])
    print(f"{tag or '-':5s} {note:26s} t {t} | val R@10 (non-memory, no hub) " + (ci(base, hv) if base is not None else f"{hv.mean():.4f}")
          + f" | mean p val {np.mean(pv):.3f} test {np.mean(pt):.3f} | train items in the top-10: val {Fv['mem'][tv].sum(1).mean():.2f}, test {Ft['mem'][tt].sum(1).mean():.2f}"
          + f" | vs m5a: overlap {ov:.2f}/10, same rank-1 {np.mean(tt[:, 0] == ref_i[:, 0]):.3f}", flush=True)
    return hv


base = run(None, mv, mt, "m5a")
for kind, tags in (("gnn", "efg"), ("mlp", "h")):
    dv_, dt_ = D[f"{kind}_val"], D[f"{kind}_test"]
    run(None, centred(mv, dv_, maskv), centred(mt, dt_, maskt), f"{kind}, centred", base)
    run("m13" + tags[0], same_mass(mv, dv_, maskv), same_mass(mt, dt_, maskt), f"{kind}, same mass, t 1.2", base, t=TT)
    if kind == "gnn":
        run("m13f", same_mass(mv, dv_, maskv), same_mass(mt, dt_, maskt), "gnn, same mass, t refit", base)
        run("m13g", order_only(mv, dv_, maskv), order_only(mt, dt_, maskt), "gnn, order only", base, t=TT)
print(f"done ({time.time() - t0:.0f}s)")
