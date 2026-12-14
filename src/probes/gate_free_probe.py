"""m5a setting with the per-query p obtained in other ways, to see what the assumed share of memory queries in test
(pi = 18,000 / 50,000 inside the gate) is worth:
  - no gate at all: constant p, p = the model's own mass on the train candidates, p = the evidence posterior as it is
  - LR calibrated on val only (E_null[LR] = 1), no test query involved
  - the gate with other values of pi, and with pi estimated from the two samples instead of assumed
Val holds no memory query, so val R@10 only measures the non-memory side; the rest is described against m5a.
Run from the repo root: python src/probes/gate_free_probe.py   (needs outputs/cache/feat26.pkl, see prior_hub_variants.py)
Writes new files only (2021190616_m11*.csv)."""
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
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]
t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem_tr[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)
sv0, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st0, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
d18 = two_case(mt, it, F18, lcat=lct18, **kw)[2]
pi0 = float(Fv["mem"].mean())
print(f"temperature {t}, rho {rho:.4f}, catalog share of the train-split memory {pi0:.3f} ({time.time() - t0:.0f}s)", flush=True)

ref = np.array([r.strip().split(",")[1:] for r in open(f"{OUT}/submissions/2021190616_m5a.csv", encoding="utf-8").read().strip().split("\n")[1:]])
ref_i = np.vectorize(pos.get)(ref)
rec = lambda s: float((top10(s, ev) == gv[:, None]).any(1).mean())
col = lambda p: np.clip(np.asarray(p, float).reshape(-1, 1), 1e-12, 1 - 1e-12)
bayes = lambda prior, lr: prior * lr / (prior * lr + 1 - prior)


def run(tag, pv, pt, note):
    pv, pt = (col(pv), col(pt)) if np.ndim(pv) else (pv, pt)
    sv, st = two_case(mv, iv, Fv, p=pv, lcat=lcv, **kw)[0], two_case(mt, it, Ft, p=pt, lcat=lct, **kw)[0]
    tt = top10(inv_softmax(st, et, n, 2.0, 0.5), et)
    write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    ov = np.mean([len(set(a) & set(b)) for a, b in zip(tt, ref_i)])
    print(f"{tag:5s} {note:46s} | val R@10 (non-memory, no hub) {rec(sv):.4f} | mean p val {np.mean(pv):.3f} test {np.mean(pt):.3f} | "
          f"train in test top-10 {Ft['mem'][tt].sum(1).mean():.2f}, rank-1 train {Ft['mem'][tt[:, 0]].mean():.3f} | "
          f"vs m5a: overlap {ov:.2f}/10, same rank-1 {np.mean(tt[:, 0] == ref_i[:, 0]):.3f}", flush=True)
    return tt


print("\n== reference")
g = Gate(dv, d18, pi0)
tt = run("m11r", g.posterior(dv, prv), g.posterior(dt, prt), "gate, pi = catalog share (m5a)")
print("   equals m5a:", bool((ids[tt] == ref).all()))

print("\n== no gate: nothing fitted on the test queries, no share inside")
run("m11a", .5, .5, "constant p = 0.5")
run("m11b", .4, .4, "constant p = 0.4 (catalog share)")
run("m11c", prv, prt, "p = model mass on the train candidates")
sig = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p) - np.log(1 - p)
run("m11d", sig(dv + logit(prv)), sig(dt + logit(prt)), "p = evidence posterior, uncalibrated (LR = e^D)")

print("\n== LR calibrated on val only: LR = exp(a D) / mean_val exp(a D), so that E_null[LR] = 1")
for tag, a in (("m11e", 1.0), ("m11f", 0.5), ("m11g", 0.25)):
    c = np.exp(a * dv).mean()
    run(tag, bayes(prv, np.exp(a * dv) / c), bayes(prt, np.exp(a * dt) / c), f"val-only LR, a = {a} (norm {c:.2f})")

print("\n== the gate with another share inside (the prior stays the model mass)")
for tag, pi in (("m11h", .20), ("m11i", .30), ("m11j", .45), ("m11k", .55)):
    g = Gate(dv, d18, pi)
    run(tag, g.posterior(dv, prv), g.posterior(dt, prt), f"gate, pi = {pi}")

print("\n== share estimated from the two samples instead of assumed: 1 - (lowest density ratio test / val)")
qs = np.arange(.05, .51, .05); ratio = np.array([np.mean(d18 <= np.quantile(dv, q)) / q for q in qs])
print("   CDF ratio test / val at the val 5% .. 50% points:", np.round(ratio, 3))
pi_hat = 1 - float(np.median(ratio)); g = Gate(dv, d18, pi_hat)
run("m11l", g.posterior(dv, prv), g.posterior(dt, prt), f"gate, pi estimated = {pi_hat:.3f}")
print(f"done ({time.time() - t0:.0f}s)")
