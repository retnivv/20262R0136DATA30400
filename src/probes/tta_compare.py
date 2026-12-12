# Effect of test-time augmentation (review-order shuffles) on val R@10, from the per-pass CE scores
# that `rerank.py --tta K` saves as <AB>/cands/<name>_val_tta<t>.npy (pass 0 = original order).
# Works on a stopped run too: uses whatever passes exist.
# usage: python tta_compare.py REPO AB_DIR NAME [REF_NAME]
#   REF_NAME: an earlier run of the same model without TTA, to check that pass 0 reproduces it
#   TTA_CANDS=<prefix> (env): candidate file the model was scored on (default hybrid_bert)
import os
import sys
from pathlib import Path
import numpy as np

REPO, AB, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
ref = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split

sys.stdout.reconfigure(encoding="utf-8")
cat, train, _ = load_data(REPO + "/data")
_, val = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gold = np.array([pos[q["item_id"]] for q in val])
passes = []
while (AB / "cands" / f"{name}_val_tta{len(passes)}.npy").exists():
    passes.append(np.load(AB / "cands" / f"{name}_val_tta{len(passes)}.npy"))
if not passes:
    sys.exit("no TTA passes found")
D = passes[0].shape[1]
c = np.load(AB / "cands" / f"{os.environ.get('TTA_CANDS', 'hybrid_bert')}_val.npz")
idx = c["idx"][:, :D]
a = float(c["alpha"])
hyb = a * c["bm25"][:, :D] + (1 - a) * c["dense"][:, :D]
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def r10(ce, w):
    s = z(ce) + w * z(hyb)
    top = np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)
    return float((top == gold[:, None]).any(1).mean())


def line(label, ce):
    best = max((r10(ce, w), w) for w in (0.25, 0.5, 1.0, 2.0))
    return f"{label:34s} CE alone {r10(ce, 0.0):.4f}   CE+hybrid {best[0]:.4f} (w={best[1]})"


print(f"{name}: {len(passes)} pass(es), val n={len(val)}, depth {D}")
if ref:
    r = np.load(AB / "cands" / f"{ref}_val_scores.npz")["ce"][:, :D]
    print(f"pass 0 vs {ref}: max |diff| {np.abs(r - passes[0]).max():.4f} "
          f"(bf16 batches differ in padding, so small differences are expected)")
for t, p in enumerate(passes):
    print(line(f"single order, pass {t}", p))
for k in range(2, len(passes) + 1):
    print(line(f"average of passes 0..{k - 1}", np.mean(passes[:k], 0)))
# how much do orders disagree? share of queries whose CE top-1 changes between pass 0 and pass t
for t in range(1, len(passes)):
    ch = (passes[0].argmax(1) != passes[t].argmax(1)).mean()
    print(f"top-1 differs between pass 0 and pass {t}: {ch:.1%} of queries")
