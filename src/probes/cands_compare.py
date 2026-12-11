# Val recall of saved hybrid candidate lists (outputs/cands/<name>_val.npz, made by hybrid.py), side by side.
# usage: python src/probes/cands_compare.py REPO name1 name2 ...      e.g. ... . hybrid_bert hybrid_c510
import sys
import numpy as np

REPO, names = sys.argv[1], sys.argv[2:]
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split

cat, train, _ = load_data(REPO + "/data")
_, val = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gold = np.array([pos[q["item_id"]] for q in val])
ks = (1, 10, 30, 50, 100)
print(f"{'candidates':24s} {'alpha':>5s}  " + "  ".join(f"R@{k:<4d}" for k in ks))
for n in names:
    try:
        d = np.load(f"{REPO}/outputs/cands/{n}_val.npz")
    except FileNotFoundError:
        print(f"{n:24s} missing")
        continue
    hit = d["idx"] == gold[:, None]
    print(f"{n:24s} {float(d['alpha']):5.2f}  " + "  ".join(f"{hit[:, :k].any(1).mean():.4f}" for k in ks))
