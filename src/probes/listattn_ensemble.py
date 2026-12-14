"""Ensembles of the baseline pilot cross-encoder (tta_shuf pass 0) with the list-layer model (listattn2) and, as
controls, with other second score sets of the same pilot size (4,000 train queries, 2 epochs, val top-30 of
hybrid_c510):
  no term   listattn2 without the layer's term (the same second model, minus the layer)
  order 2   the baseline model itself on a second review order (tta_shuf pass 1): no second model
  dapt      a plain cross-encoder from the domain-pretrained init (dapt_ce): an independent second model
  large     bert-large, same recipe (large_hn3f_shuf2)
Ensemble = z(a) + z(b) per query, then + w z(hybrid). val R@10 (R@1); paired bootstrap (5,000 resamples, seed 42).
usage (repo root): python src/probes/listattn_ensemble.py
"""
import sys
import numpy as np
sys.path.insert(0, "src")
from utils import load_data, train_val_split

AB = "outputs/ab/cands"
cat, full, _ = load_data("data"); _, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gold = np.array([pos[q["item_id"]] for q in val]); nq = len(val)
c = np.load(f"{AB}/hybrid_c510_val.npz"); D = 30; idx = c["idx"][:, :D]
a = float(c["alpha"]); hyb = a * c["bm25"][:, :D] + (1 - a) * c["dense"][:, :D]
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def npz(name):
    f = np.load(f"{AB}/{name}_val_scores.npz"); assert (f["idx"][:, :D] == idx).all(), name
    return f["ce"][:, :D]


S = {"base": np.load(f"{AB}/tta_shuf_val_tta0.npy")[:, :D], "list layer": npz("listattn2"),
     "no term": np.load(f"{AB}/listattn2_val_base.npy"), "order 2": np.load(f"{AB}/tta_shuf_val_tta1.npy")[:, :D],
     "dapt": npz("dapt_ce"), "large": npz("large_hn3f_shuf2")}


def hits(ce, w, k=10):
    return (np.take_along_axis(idx, np.argsort(-(z(ce) + w * z(hyb)), 1)[:, :k], 1) == gold[:, None]).any(1).astype(float)


B = np.random.default_rng(42).integers(0, nq, (5000, nq))


def ci(x, y):
    d = y - x; bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


ens = lambda *ks: sum(z(S[k]) for k in ks) / len(ks) ** 0.5   # keeps the scale of one z-score, so w means the same
W = (0.5, 1.0, 2.0)
print("single models, R@10 (R@1): CE alone | + w z(hybrid), w = 0.5 / 1 / 2")
for k in S:
    print(f"  {k:11s} {hits(S[k], 0).mean():.4f} ({hits(S[k], 0, 1).mean():.4f}) | " + " / ".join(f"{hits(S[k], w).mean():.4f}" for w in W))
ref = {w: hits(S["base"], w) for w in (0.0,) + W}
print("ensembles; difference to the baseline alone at the same w")
rows = [("base", "list layer"), ("base", "no term"), ("base", "order 2"), ("base", "dapt"), ("base", "large"),
        ("base", "order 2", "list layer"), ("base", "dapt", "list layer"), ("base", "dapt", "no term"), ("base", "dapt", "large")]
E = {}
for ks in rows:
    e = E[ks] = ens(*ks)
    print(f"  {' + '.join(ks):30s} CE alone {hits(e, 0).mean():.4f} {ci(ref[0.0], hits(e, 0))} | w=1 {hits(e, 1).mean():.4f} ({hits(e, 1, 1).mean():.4f}) {ci(ref[1.0], hits(e, 1))}"
          f" | w=0.5 {hits(e, 0.5).mean():.4f} | w=2 {hits(e, 2).mean():.4f}")
print("the layer's part, w = 1:")
for x, y in ((("base", "no term"), ("base", "list layer")), (("base", "order 2"), ("base", "list layer")), (("base", "dapt"), ("base", "list layer")),
             (("base", "dapt"), ("base", "dapt", "list layer")), (("base", "dapt", "no term"), ("base", "dapt", "list layer"))):
    print(f"  [{' + '.join(y)}] - [{' + '.join(x)}]: R@10 {ci(hits(E[x], 1), hits(E[y], 1))}, R@1 {ci(hits(E[x], 1, 1), hits(E[y], 1, 1))}")
