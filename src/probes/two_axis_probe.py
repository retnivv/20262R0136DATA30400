# Two-axis matching on the val stand-in of review_memory_sim.py (BM25 only, CPU):
#   axis 1: query reviews <-> item metadata      (all 50k items)
#   axis 2: query reviews <-> reviews attached to the item ("memory"; train-split items + 40% of val gold items)
# Compared with appending the memory reviews to the item text. Also: does cutting the item text hurt?
# usage: python src/probes/two_axis_probe.py [repo_dir]
import random
import sys

import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text  # noqa: E402
from bm25 import BM25  # noqa: E402

cat, train, _ = load_data(REPO + "/data")
tr, va = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
txt = lambda rs: " ".join(r["text"] for r in rs)
meta = [item_text(c) for c in cat]
gv = np.array([pos[q["item_id"]] for q in va])
Q = [txt(q["reviews"][2:]) for q in va]
has = np.array([random.Random(42 + i).random() < 0.4 for i in range(len(va))])
mem = {pos[q["item_id"]]: txt(q["reviews"][:2]) for q in tr}
for i, q in enumerate(va):
    if has[i]:
        mem[gv[i]] = txt(q["reviews"][:2])
n = len(cat)


def full_scores(bm, queries):
    q = bm.query_matrix(queries, "log")
    return np.vstack([(q[s:s + 500] @ bm.W).toarray() for s in range(0, q.shape[0], 500)]).astype(np.float32)


def report(name, S):
    top = np.argpartition(-S, 10, axis=1)[:, :10]
    hit = (top == gv[:, None]).any(1)
    print(f"{name:62s} all {hit.mean():.3f} | gold has reviews {hit[has].mean():.3f} | none {hit[~has].mean():.3f}")


z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
M = full_scores(BM25(3.0, 1.0).fit(meta), Q)
report("axis 1 only (metadata)", M)
report("appended (metadata + memory in one text)", full_scores(BM25(3.0, 1.0).fit(
    [m + " " + mem.get(i, "") for i, m in enumerate(meta)]), Q))

mem_ids = np.array(sorted(mem))
Rm = full_scores(BM25(1.2, 0.75).fit([mem[i] for i in mem_ids]), Q)      # scores over memory items only
Rz = z(Rm)
Mz = z(M)
for t in [0.0, 1.0, 2.0, 3.0]:
    for w in [0.5, 1.0]:
        S = Mz.copy()
        S[:, mem_ids] += w * np.maximum(Rz - t, 0)      # bonus only when the review match stands out
        report(f"two axes: z(meta) + {w} * max(z(review) - {t}, 0)", S)

# item text cut: first 200 words (~256 BERT tokens) vs 300 (~384) vs 400 (~512) vs full
for nw in [200, 300, 400]:
    report(f"axis 1 only, item text cut to first {nw} words",
           full_scores(BM25(3.0, 1.0).fit([" ".join(m.split()[:nw]) for m in meta]), Q))

# variant: only the top-k review matches of each query get a bonus (keeps the other 18k memory items neutral)
for k in [3, 10, 30]:
    top = np.argpartition(-Rz, k, axis=1)[:, :k]
    for w in [0.5, 1.0, 2.0]:
        S = Mz.copy()
        rows = np.arange(len(va))[:, None]
        S[rows, mem_ids[top]] += w * Rz[rows, top]
        report(f"two axes: z(meta) + {w} * z(review), review top-{k} only", S)
