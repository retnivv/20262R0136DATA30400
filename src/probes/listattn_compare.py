"""Reads the pilot of src/probes/listattn_local.sh against the baseline pilot tta_shuf (pass 0), val top-30.
Three score sets on the same candidates (hybrid_c510):
  base     tta_shuf_val_tta0.npy          plain cross-encoder
  joint    <name>_val_scores.npz["ce"]    cross-encoder + list layer, trained together
  no term  <name>_val_base.npy            the joint model's cross-encoder logits without the layer's term
R@10 / R@1 for CE alone and CE + w z(hybrid); paired bootstrap (5,000 resamples, seed 42) of the differences.
usage (repo root): python src/probes/listattn_compare.py [name]        (default listattn2)
"""
import sys
import numpy as np
sys.path.insert(0, "src")
from utils import load_data, train_val_split

name = sys.argv[1] if len(sys.argv) > 1 else "listattn2"; AB = "outputs/ab/cands"
cat, full, _ = load_data("data"); _, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gold = np.array([pos[q["item_id"]] for q in val]); nq = len(val)
J = np.load(f"{AB}/{name}_val_scores.npz"); idx = J["idx"]; D = idx.shape[1]
c = np.load(f"{AB}/hybrid_c510_val.npz"); assert (c["idx"][:, :D] == idx).all()
a = float(c["alpha"]); hyb = a * c["bm25"][:, :D] + (1 - a) * c["dense"][:, :D]
S = {"base": np.load(f"{AB}/tta_shuf_val_tta0.npy")[:, :D], "joint": J["ce"], "no term": np.load(f"{AB}/{name}_val_base.npy")}
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def hits(ce, w, k=10):
    return (np.take_along_axis(idx, np.argsort(-(z(ce) + w * z(hyb)), 1)[:, :k], 1) == gold[:, None]).any(1).astype(float)


B = np.random.default_rng(42).integers(0, nq, (5000, nq))


def ci(x, y):
    d = y - x; bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] (gained {int((d > 0).sum())}, lost {int((d < 0).sum())})"


W = (0.0, 0.25, 0.5, 1.0, 2.0)
print(f"{name}: val n={nq}, depth {D}; R@10 (R@1)")
for k, ce in S.items():
    print(f"  {k:8s} " + "  ".join(f"w={w}: {hits(ce, w).mean():.4f} ({hits(ce, w, 1).mean():.4f})" for w in W))
for w, label in ((0.0, "CE alone"), (1.0, "CE + hybrid (w=1)")):
    print(f"{label}, R@10:")
    for x, y in (("base", "joint"), ("base", "no term"), ("no term", "joint")):
        print(f"  {y} - {x}: {ci(hits(S[x], w), hits(S[y], w))}")
    print(f"  R@1, joint - base: {ci(hits(S['base'], w, 1), hits(S['joint'], w, 1))}")
bw = {k: max(W, key=lambda w: hits(ce, w).mean()) for k, ce in S.items()}
print(f"best weight each: base w={bw['base']} {hits(S['base'], bw['base']).mean():.4f}, joint w={bw['joint']} {hits(S['joint'], bw['joint']).mean():.4f}: "
      f"{ci(hits(S['base'], bw['base']), hits(S['joint'], bw['joint']))}")
print(f"ensemble z(base) + z(joint), w=1: {hits(z(S['base']) + z(S['joint']), 1.0).mean():.4f}")
