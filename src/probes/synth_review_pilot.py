# Pilot for GPT synthetic reviews: do they move val gold items up inside the current best top-K?
#   select: sample val queries, write the union of their top-K candidates (item_ids only) to a json
#   eval:   BM25 between the query reviews and (a) item text, (b) item text + synthetic reviews,
#           (c) synthetic reviews alone; fuse each with the current score over the same top-K.
# Every candidate of a pilot query gets synthetic reviews, so the comparison inside top-K is fair.
# (a) is the control: a gain from (b)/(c) must beat simply re-adding plain BM25.
# usage: python synth_review_pilot.py select REPO RES_DIR OUT_ITEMS [n_query top_k]
#        python synth_review_pilot.py eval   REPO RES_DIR SYNTH_JSON [n_query top_k]
import json, random, sys
import numpy as np

mode, REPO, RES = sys.argv[1], sys.argv[2], sys.argv[3]
NQ = int(sys.argv[5]) if len(sys.argv) > 5 else 200
K = int(sys.argv[6]) if len(sys.argv) > 6 else 15
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text, query_text
from bm25 import BM25

sys.stdout.reconfigure(encoding="utf-8")
cat, train, _ = load_data(REPO + "/data")
_, val = train_val_split(train)
ids = np.array([c["item_id"] for c in cat])
pos = {x: i for i, x in enumerate(ids)}
F = np.load(RES + "/st_final_val_scores.npz")
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
base_full = z(F["ce"]) + float(F["w"]) * z(F["hyb"])
order = np.argsort(-base_full, 1)
rows = sorted(random.Random(42).sample(range(len(val)), NQ))
cand = np.take_along_axis(F["idx"], order, 1)[rows, :K]      # catalog indices, current ranking
base = np.take_along_axis(base_full, order, 1)[rows, :K]
gold = np.array([pos[val[r]["item_id"]] for r in rows])
in_k = (cand == gold[:, None]).any(1)

if mode == "select":
    items = sorted({ids[j] for j in cand.ravel()})
    json.dump(items, open(sys.argv[4], "w"))
    print(f"{NQ} val queries x top-{K}: {len(items)} items, gold inside top-{K} {in_k.mean():.3f}")
    sys.exit()

syn = json.load(open(sys.argv[4], encoding="utf-8"))
# Some calls returned fewer items than asked. Compare only over candidates that HAVE synthetic reviews
# (same subset for base and fused scores) and drop queries whose gold item has none.
cov = np.vectorize(lambda j: ids[j] in syn)(cand)
gold_cov = cov[np.arange(NQ), (cand == gold[:, None]).argmax(1)] | ~in_k
print(f"synthetic reviews for {cov.mean():.3f} of candidate slots; queries kept {gold_cov.sum()}/{NQ}")
cand, base, gold, cov = cand[gold_cov], base[gold_cov], gold[gold_cov], cov[gold_cov]
rows = [r for r, k in zip(rows, gold_cov) if k]
MASK = np.where(cov, 0.0, -1e9)
srev = lambda it: " ".join(syn.get(it["item_id"], []))
docs = {"plain": [item_text(it) for it in cat],
        "plain+syn": [item_text(it) + " " + srev(it) for it in cat],
        "syn only": [srev(it) for it in cat]}
qs = [query_text(val[r]) for r in rows]


def rank_of_gold(score):
    o = np.argsort(-(score + MASK), 1)
    hit = np.take_along_axis(cand, o, 1) == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 999)


r0 = rank_of_gold(base)
print(f"base (covered candidates only): R@10 {(r0 <= 10).mean():.3f}, MRR@{K} {np.where(r0 < 999, 1 / r0, 0).mean():.4f}, gold in top-{K} {in_k.mean():.3f}")
for name, d in docs.items():
    b = BM25(3.0, 1.0).fit(d)
    sc = (b.query_matrix(qs, "log") @ b.W).toarray()
    sig = np.take_along_axis(sc, cand, 1)
    m = np.where(cov, sig, np.nan); sig = np.where(cov, sig, np.nanmean(m, 1, keepdims=True))  # z over covered only
    r_alone = rank_of_gold(sig)
    print(f"[{name}] alone: R@10 {(r_alone <= 10).mean():.3f}, MRR {np.where(r_alone < 999, 1 / r_alone, 0).mean():.4f}")
    for w in [0.25, 0.5, 1.0, 2.0]:
        r = rank_of_gold(base + w * z(sig))
        print(f"  base + {w:g}*z: R@10 {(r <= 10).mean():.3f}, MRR {np.where(r < 999, 1 / r, 0).mean():.4f}, "
              f"gold up {(r < r0).sum()} / down {(r > r0).sum()}")
