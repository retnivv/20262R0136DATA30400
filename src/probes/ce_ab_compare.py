# Compare small cross-encoders trained by src/probes/ce_ab_local.sh on the same val top-30,
# overall and by query length (long queries are the ones a 512-token cut loses).
# usage: python ce_ab_compare.py REPO AB_DIR name1 name2 ...
import sys
import numpy as np

REPO, AB = sys.argv[1], sys.argv[2]
names = sys.argv[3:]
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, query_text
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
cat, train, _ = load_data(REPO + "/data")
_, val = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gold = np.array([pos[q["item_id"]] for q in val])
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
L = np.array([len(tok.tokenize(query_text(q))) for q in val])
buckets = [(0, 450, "<=450 tok"), (450, 700, "450-700"), (700, 10**9, ">700")]
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def hits(idx, s):
    return (np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1) == gold[:, None]).any(1)


print("R@10 on val top-30 (n=2000); 'CE' = cross-encoder alone, '+hyb' = z(ce) + w z(hybrid), best w of 0.5/1/2")
print(f"{'run':28s} {'CE':>6s} {'+hyb':>6s}  " + "  ".join(f"{b[2]:>14s}" for b in buckets))
last_idx = None
for n in names:
    d = np.load(f"{AB}/cands/{n}_val_scores.npz")
    idx, ce, hyb = d["idx"][:, :30], d["ce"][:, :30], d["hyb"][:, :30]
    if last_idx is None or idx.shape != last_idx.shape or (idx != last_idx).any():
        # a new candidate list (arms may use different hybrids): its own "no CE" row
        h = hits(idx, hyb)
        label = "hybrid only (no CE)" if last_idx is None else f"hybrid only, cands of {n}"
        print(f"{label[:28]:28s} {'':>6s} {h.mean():6.3f}  " +
              "  ".join(f"{h[(L > lo) & (L <= hi)].mean():14.3f}" for lo, hi, _ in buckets))
        last_idx = idx
    c = hits(idx, ce)
    fused = max((hits(idx, z(ce) + w * z(hyb)) for w in (0.5, 1.0, 2.0)), key=lambda x: x.mean())
    print(f"{n:28s} {c.mean():6.3f} {fused.mean():6.3f}  " +
          "  ".join(f"{c[(L > lo) & (L <= hi)].mean():6.3f}/{fused[(L > lo) & (L <= hi)].mean():.3f}"
                    for lo, hi, _ in buckets))
print("bucket columns: CE alone / CE + hybrid; queries per bucket:",
      [int(((L > lo) & (L <= hi)).sum()) for lo, hi, _ in buckets])
