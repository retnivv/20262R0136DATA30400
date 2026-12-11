# Upper bound for adding "review memory" candidates at the retrieval stage (2026-12-11).
# Review-to-review BM25 (query reviews vs the 5 reviews of each train-split item, 18k), as review_match_probe.py.
# For queries whose best memory match is clear (margin best - 2nd above a null quantile), how often is that
# train item outside the current hybrid top-100 (so the final fusion never sees it)?
# Null = val queries: their gold is never a train-split item, so every val "match" is a false one.
# usage: python src/probes/memory_outside_probe.py REPO [CANDS=hybrid_bert]
import sys
import numpy as np

REPO = sys.argv[1]
CANDS = sys.argv[2] if len(sys.argv) > 2 else "hybrid_bert"
sys.path.insert(0, REPO + "/src")
from bm25 import BM25
from utils import load_data, query_text, train_val_split

cat, train, test = load_data(REPO + "/data")
tr, va = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
mem_item = np.array([pos[q["item_id"]] for q in tr])
b = BM25(1.2, 0.75).fit([query_text(q) for q in tr])


def best2(qs):
    q = b.query_matrix([query_text(x) for x in qs], "log")
    top, marg = [], []
    for s in range(0, q.shape[0], 1000):
        sc = (q[s:s + 1000] @ b.W).toarray()
        i2 = np.argpartition(-sc, 1, axis=1)[:, :2]
        v2 = np.take_along_axis(sc, i2, 1)
        o = np.argsort(-v2, 1)
        top.append(np.take_along_axis(i2, o, 1)[:, 0])
        v2 = np.take_along_axis(v2, o, 1)
        marg.append(v2[:, 0] - v2[:, 1])
    return mem_item[np.concatenate(top)], np.concatenate(marg)


def load_cands(split, qs):
    d = np.load(f"{REPO}/outputs/cands/{CANDS}_{split}.npz")
    assert list(d["qids"]) == [q["query_id"] for q in qs], "candidate order differs from query order"
    return d["idx"]


for name, qs in (("val", va), ("test", test)):
    item, m = best2(qs)
    idx = load_cands(name, qs)
    rank = np.full(len(qs), 999)
    hit = idx == item[:, None]
    rank[hit.any(1)] = hit.argmax(1)[hit.any(1)] + 1
    if name == "val":
        val_m, val_rank = m, rank
    else:
        test_m, test_rank = m, rank

print(f"review-memory best match (18k train-split items) vs {CANDS} top-100; val = null (no true matches)")
print(f"{'margin above null q':>20s} | {'val: share / outside top-100':>28s} | {'test: share / outside top-100 / in top-10':>40s} | test excess outside")
for qn in (0.9, 0.99, 0.999):
    t = np.quantile(val_m, qn)
    v, te = val_m > t, test_m > t
    v_out = (v & (val_rank > 100)).mean()
    t_out = (te & (test_rank > 100)).mean()
    t_top10 = (te & (test_rank <= 10)).mean()
    excess = (t_out - v_out) * len(test_m)
    print(f"{qn:>20.3f} | {v.mean():10.3f} / {v_out:8.4f}        | {te.mean():10.3f} / {t_out:8.4f} / {t_top10:8.4f}           | "
          f"~{excess:.0f} queries ({excess / len(test_m):.2%})")
print("share = queries with a clear match; outside = clear match whose item is not in the top-100 (per query, all queries);")
print("test excess outside = test rate - null rate, times 19,858: roughly the real train-item answers the candidates miss.")
