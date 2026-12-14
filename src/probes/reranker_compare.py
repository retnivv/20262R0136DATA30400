"""Reads the pilots of src/probes/reranker_local.sh (cross-encoders started from MS MARCO reranker checkpoints)
against the bert-base pilot tta_shuf (pass 0), all on val top-30 of hybrid_c510, 4,000 train queries, 2 epochs.
For every new score set: R@10 / R@1 alone and with w z(hybrid); the difference to the baseline; the ensemble with
the baseline (z(a) + z(b) per query, scaled back to one z-score); and, as controls for "one more model", the
ensembles of the baseline with its own second review order, with the domain-pretrained pilot (dapt_ce) and with
bert-large (large_hn3f_shuf2). Paired bootstrap, 5,000 resamples, seed 42.
usage (repo root): python src/probes/reranker_compare.py [name ...]        (default: rr_minilm rr_electra)
"""
import os
import sys
import numpy as np
sys.path.insert(0, "src")
from utils import load_data, train_val_split

AB = "outputs/ab/cands"
names = sys.argv[1:] or ["rr_minilm", "rr_electra"]
cat, full, _ = load_data("data"); _, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gold = np.array([pos[q["item_id"]] for q in val]); nq = len(val)
c = np.load(f"{AB}/hybrid_c510_val.npz"); D = 30; idx = c["idx"][:, :D]
a = float(c["alpha"]); hyb = a * c["bm25"][:, :D] + (1 - a) * c["dense"][:, :D]
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def npz(name):
    f = np.load(f"{AB}/{name}_val_scores.npz"); assert (f["idx"][:, :D] == idx).all(), name
    return f["ce"][:, :D]


S = {"base": np.load(f"{AB}/tta_shuf_val_tta0.npy")[:, :D], "order 2": np.load(f"{AB}/tta_shuf_val_tta1.npy")[:, :D],
     "dapt": npz("dapt_ce"), "large": npz("large_hn3f_shuf2")}
names = [n for n in names if os.path.exists(f"{AB}/{n}_val_scores.npz")]
for n in names:
    S[n] = npz(n)


def hits(ce, w, k=10):
    return (np.take_along_axis(idx, np.argsort(-(z(ce) + w * z(hyb)), 1)[:, :k], 1) == gold[:, None]).any(1).astype(float)


B = np.random.default_rng(42).integers(0, nq, (5000, nq))


def ci(x, y):
    d = y - x; bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


ens = lambda *ks: sum(z(S[k]) for k in ks) / len(ks) ** 0.5
W = (0.25, 0.5, 1.0, 2.0)
print(f"val n={nq}, depth {D}. single models, R@10 (R@1): CE alone | + w z(hybrid), w = " + " / ".join(map(str, W)))
for k in S:
    print(f"  {k:11s} {hits(S[k], 0).mean():.4f} ({hits(S[k], 0, 1).mean():.4f}) | " + " / ".join(f"{hits(S[k], w).mean():.4f}" for w in W)
          + f"   (w=1 R@1 {hits(S[k], 1, 1).mean():.4f})")
ref = {w: hits(S["base"], w) for w in (0.0,) + W}
print("against the baseline alone, R@10:")
for n in names:
    bw = max(W, key=lambda w: hits(S[n], w).mean()); bb = max(W, key=lambda w: ref[w].mean())
    print(f"  {n}: CE alone {ci(ref[0.0], hits(S[n], 0))} | w=1 {ci(ref[1.0], hits(S[n], 1))} | best w each ({bw} vs {bb}) {ci(ref[bb], hits(S[n], bw))}"
          f" | R@1 at w=1 {ci(hits(S['base'], 1, 1), hits(S[n], 1, 1))}")
print("ensembles with the baseline; difference to the baseline alone at the same w:")
rows = [("base", n) for n in names] + [("base", "order 2"), ("base", "dapt"), ("base", "large")]
rows += [("base", "dapt", n) for n in names] + [("base", "dapt", "large")]
if len(names) > 1:
    rows += [("base",) + tuple(names), ("base", "dapt") + tuple(names), tuple(names)]
E = {}
for ks in rows:
    e = E[ks] = ens(*ks)
    print(f"  {' + '.join(ks):36s} CE alone {hits(e, 0).mean():.4f} {ci(ref[0.0], hits(e, 0))} | w=1 {hits(e, 1).mean():.4f} ({hits(e, 1, 1).mean():.4f}) {ci(ref[1.0], hits(e, 1))}"
          f" | w=0.5 {hits(e, 0.5).mean():.4f} | w=2 {hits(e, 2).mean():.4f}")
print("is the new model a better partner than the controls? w = 1, R@10:")
for n in names:
    for ctl in ("order 2", "dapt", "large"):
        print(f"  [base + {n}] - [base + {ctl}]: {ci(hits(E[('base', ctl)], 1), hits(E[('base', n)], 1))}")
    print(f"  [base + dapt + {n}] - [base + dapt]: {ci(hits(E[('base', 'dapt')], 1), hits(E[('base', 'dapt', n)], 1))}")
print("agreement of rank 1 with the baseline (share of queries with the same top item, CE alone):")
for n in names + ["order 2", "dapt", "large"]:
    print(f"  {n}: {(np.argmax(S[n], 1) == np.argmax(S['base'], 1)).mean():.3f}")
print("on top of the three-model control (base + dapt + large), and as a replacement for the baseline; difference to the reference at the same w:")


def row(ks, refks):
    e, r = ens(*ks), ens(*refks)
    print(f"  [{' + '.join(ks)}] - [{' + '.join(refks)}]: CE alone {hits(e, 0).mean():.4f} {ci(hits(r, 0), hits(e, 0))} | w=1 {hits(e, 1).mean():.4f} ({hits(e, 1, 1).mean():.4f}) {ci(hits(r, 1), hits(e, 1))}"
          f" | w=0.5 {hits(e, 0.5).mean():.4f}")


for n in names:
    row(("base", "dapt", "large", n), ("base", "dapt", "large"))
    row((n, "dapt", "large"), ("base", "dapt", "large"))
    row((n, "dapt"), ("base", "dapt"))
