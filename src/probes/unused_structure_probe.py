"""Unused-structure probe (2026-12-13): ids, file order, order of reviews inside an instance,
and the direction of the time gap between a test query and its matched train item.
Reads only the provided data and one of our own submission files (no labels)."""
import csv
import gzip
import json
import sys
from collections import Counter

import numpy as np

rng = np.random.default_rng(42)
D = "data/"
cat = json.load(gzip.open(D + "catalog.json.gz", "rt", encoding="utf-8"))
tr = json.load(gzip.open(D + "train_gold.json.gz", "rt", encoding="utf-8"))
te = json.load(gzip.open(D + "test_queries.json.gz", "rt", encoding="utf-8"))
pos = {c["item_id"]: i for i, c in enumerate(cat)}

print("== 1. id formats")
print("catalog item_id:", [c["item_id"] for c in cat[:5]], [c["item_id"] for c in cat[-3:]])
print("train query_id:", [q["query_id"] for q in tr[:5]], "item:", [q["item_id"] for q in tr[:5]])
print("test query_id:", [q["query_id"] for q in te[:5]], [q["query_id"] for q in te[-3:]])
print("item_id length counts:", Counter(len(c["item_id"]) for c in cat).most_common(5))
print("item_id first 2 chars:", Counter(c["item_id"][:2] for c in cat).most_common(8))
print("catalog sorted by id:", all(cat[i]["item_id"] <= cat[i + 1]["item_id"] for i in range(len(cat) - 1)))


def ts(q):
    return np.array([r["timestamp"] for r in q["reviews"]], dtype=np.float64)


def years(t):
    t = np.asarray(t, dtype=np.float64)
    if np.nanmedian(t) > 1e11:
        t = t / 1000.0
    return 1970 + t / (365.25 * 86400)


tr_t = np.array([years(ts(q)) for q in tr])
te_t = np.array([years(ts(q)) for q in te])
tr_pos = np.array([pos[q["item_id"]] for q in tr])
tr_med = np.median(tr_t, 1)

print("\n== 2. does catalog position / file order carry information? (train only)")
print("corr(train row, catalog position) =", round(float(np.corrcoef(np.arange(len(tr)), tr_pos)[0, 1]), 4))
print("corr(catalog position, median year) =", round(float(np.corrcoef(tr_pos, tr_med)[0, 1]), 4))
print("corr(train row, median year) =", round(float(np.corrcoef(np.arange(len(tr)), tr_med)[0, 1]), 4))
o = np.argsort(tr_pos)
adj = np.abs(np.diff(tr_med[o]))
perm = np.abs(np.diff(tr_med[rng.permutation(len(tr))]))
print("mean |year gap| between catalog-adjacent train items:", round(float(adj.mean()), 3), "random:", round(float(perm.mean()), 3))
leaf = np.array([q["category_path"] if isinstance(q["category_path"], str) else " > ".join(q["category_path"]) for q in tr])
same = (leaf[o][1:] == leaf[o][:-1]).mean()
pr = rng.permutation(len(tr))
print("same category between catalog-adjacent train items:", round(float(same), 4), "random:", round(float((leaf[pr][1:] == leaf[pr][:-1]).mean()), 4))
same_row = (leaf[1:] == leaf[:-1]).mean()
print("same category between adjacent train rows:", round(float(same_row), 4))
adj_row = np.abs(np.diff(tr_med))
print("mean |year gap| between adjacent train rows:", round(float(adj_row.mean()), 3))

# if ids look like ASINs, does the id string order follow time?
ids = np.array([q["item_id"] for q in tr])
rank = np.argsort(np.argsort(ids))
from scipy.stats import spearmanr

print("spearman(item_id string rank, median year) =", round(float(spearmanr(rank, tr_med)[0]), 4))

print("\n== 3. order of the five reviews inside an instance")
for name, T in (("train", tr_t), ("test", te_t)):
    asc = (np.diff(T, axis=1) >= 0).all(1).mean()
    desc = (np.diff(T, axis=1) <= 0).all(1).mean()
    print(f"{name}: time ascending {asc:.4f} descending {desc:.4f} (chance 0.0083)")
for name, Q in (("train", tr), ("test", te)):
    H = np.array([[r["helpful_vote"] for r in q["reviews"]] for q in Q], dtype=float)
    asc = (np.diff(H, axis=1) >= 0).all(1).mean()
    desc = (np.diff(H, axis=1) <= 0).all(1).mean()
    L = np.array([[len(r["text"]) for r in q["reviews"]] for q in Q], dtype=float)
    print(f"{name}: helpful non-decreasing {asc:.4f} non-increasing {desc:.4f}; "
          f"length ascending {(np.diff(L,axis=1)>=0).all(1).mean():.4f} descending {(np.diff(L,axis=1)<=0).all(1).mean():.4f}")
    # position effect: mean rank of each slot
    print("   mean helpful by slot:", np.round(H.mean(0), 2), " mean length by slot:", np.round(L.mean(0), 0))
print("   mean year by slot (train):", np.round(tr_t.mean(0), 3))

print("\n== 4. time span inside an instance")
span = tr_t.max(1) - tr_t.min(1)
print("train span years: median", round(float(np.median(span)), 2), "p10", round(float(np.quantile(span, .1)), 2), "p90", round(float(np.quantile(span, .9)), 2))
span_te = te_t.max(1) - te_t.min(1)
print("test span years: median", round(float(np.median(span_te)), 2))
print("train year range:", round(float(tr_t.min()), 2), round(float(tr_t.max()), 2), "test:", round(float(te_t.min()), 2), round(float(te_t.max()), 2))

if len(sys.argv) > 1:
    print("\n== 5. direction of the gap: test query vs the train item our file ranks first")
    item_row = {q["item_id"]: i for i, q in enumerate(tr)}
    rows = list(csv.reader(open(sys.argv[1], encoding="utf-8")))[1:]
    assert len(rows) == len(te)
    qi, ti = [], []
    for i, r in enumerate(rows):
        if r[1] in item_row:
            qi.append(i)
            ti.append(item_row[r[1]])
    qi, ti = np.array(qi), np.array(ti)
    print("test queries whose rank-1 is a train item:", len(qi), round(len(qi) / len(te), 4))
    a, b = te_t[qi], tr_t[ti]

    def report(a, b, tag):
        d = np.median(a, 1) - np.median(b, 1)
        allgt = (a.min(1) > b.max(1)).mean()
        alllt = (a.max(1) < b.min(1)).mean()
        # rank-sum statistic: how many (test, train) review pairs have test later
        u = (a[:, :, None] > b[:, None, :]).mean((1, 2))
        print(f"{tag}: median diff mean {d.mean():+.3f} y, share diff>0 {np.mean(d>0):.4f}, "
              f"all test later {allgt:.4f}, all test earlier {alllt:.4f} (chance 0.0040 each), "
              f"mean P(test review later) {u.mean():.4f}, share u==1 or 0: {np.mean((u==1)|(u==0)):.4f}")
        print("   u histogram (0..1, 6 bins):", np.round(np.histogram(u, bins=6, range=(0, 1))[0] / len(u), 3))
        return d

    d = report(a, b, "matched")
    # null with the same closeness: split each train instance 2 vs 3 cannot be compared directly; use a time-matched random item
    # null: pair each query with the train item of closest median time among 50 random ones
    nb = []
    for i in qi:
        c = rng.integers(0, len(tr), 50)
        nb.append(c[np.argmin(np.abs(tr_med[c] - np.median(te_t[i])))])
    report(a, tr_t[np.array(nb)], "time-matched random")
    print("   |median diff| quantiles matched:", np.round(np.quantile(np.abs(d), [.25, .5, .75, .9]), 3))
    # exact duplicates between a query and its matched train item
    dup_ts = np.mean([(len(set(te_t[i]) & set(tr_t[j])) > 0) for i, j in zip(qi, ti)])
    txt = np.mean([len({r["text"] for r in te[i]["reviews"]} & {r["text"] for r in tr[j]["reviews"]}) > 0 for i, j in zip(qi, ti)])
    print("   share with an identical timestamp:", round(float(dup_ts), 4), " identical review text:", round(float(txt), 4))
    # interleaving: do test reviews fall inside the train item's range?
    inside = ((a >= b.min(1, keepdims=True)) & (a <= b.max(1, keepdims=True))).mean()
    print("   share of test reviews inside the train item's [min, max]:", round(float(inside), 4))
    # helpful votes direction
    Ha = np.array([[r["helpful_vote"] for r in te[i]["reviews"]] for i in qi], dtype=float)
    Hb = np.array([[r["helpful_vote"] for r in tr[j]["reviews"]] for j in ti], dtype=float)
    print("   helpful: mean test", round(float(Ha.mean()), 2), "train", round(float(Hb.mean()), 2),
          " share max(test) <= min(train):", round(float((Ha.max(1) <= Hb.min(1)).mean()), 4),
          " share min(test) >= max(train):", round(float((Ha.min(1) >= Hb.max(1)).mean()), 4))
    La = np.array([[len(r["text"]) for r in te[i]["reviews"]] for i in qi], dtype=float)
    Lb = np.array([[len(r["text"]) for r in tr[j]["reviews"]] for j in ti], dtype=float)
    print("   length: mean test", round(float(La.mean()), 1), "train", round(float(Lb.mean()), 1))
print("\noverall: train mean helpful", round(float(np.mean([r["helpful_vote"] for q in tr for r in q["reviews"]])), 3),
      "test", round(float(np.mean([r["helpful_vote"] for q in te for r in q["reviews"]])), 3))
print("overall: train mean year", round(float(tr_t.mean()), 3), "test", round(float(te_t.mean()), 3))
