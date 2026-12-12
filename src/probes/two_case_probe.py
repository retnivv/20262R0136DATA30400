# Two-case ranking with the review memory, prototype (2026-12-12). CPU, about 2 min, no training.
# A test answer is either a train item (we hold 5 train reviews of it: "memory" case) or not. The current rule adds
# one review score to every query, so train items gain everywhere, also where the answer is not a train item.
# Here the 100 candidates are split into train items and the rest, each side is ranked on its own, and the two lists
# are merged by the probability that the item is the answer:
#   train candidates     : P_A(i) ~ exp((meta_i + w * rev_i) / t)   rev = review-to-review BM25, z-scored over all train review sets
#   non-train candidates : P_B(i) ~ exp(meta_i / t)
#   order by  p * P_A(i)  (train items)  or  (1 - p) * P_B(i)  (the rest),   p = prior share of memory queries
# meta = z(CE) + w_hyb z(hybrid) of the cross-encoder score file. t is fitted on val (non-train side).
# Also a fixed split: k train items first, then 10 - k non-train items.
# Val gold is never a train-split item, so val shows only what a NON-memory query gets under each rule.
# The memory side cannot be measured locally; only the leaderboard can.
# No test labels are used. The label-free counts in part 1 compare test with val (val = behaviour without memory).
# usage: python src/probes/two_case_probe.py REPO OUT DST [SCORES=final_teacher]
#   REPO = repo dir (data/, src/), OUT = outputs dir holding cands/<SCORES>_{val,test}_scores.npz, DST = dir for the CSVs
import sys
import time
import numpy as np

REPO, OUT, DST = sys.argv[1], sys.argv[2], sys.argv[3]
SCORES = sys.argv[4] if len(sys.argv) > 4 else "final_teacher"
sys.path.insert(0, REPO + "/src")
from bm25 import BM25
from utils import item_text, load_data, query_text, train_val_split, write_submission

cat, full, test = load_data(REPO + "/data")
tr, va = train_val_split(full)
N = len(cat)
ids = np.array([c["item_id"] for c in cat])
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
V = np.load(f"{OUT}/cands/{SCORES}_val_scores.npz")
T = np.load(f"{OUT}/cands/{SCORES}_test_scores.npz")
idx_v, idx_t = V["idx"], T["idx"]
meta_v = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
meta_t = z(T["ce"]) + float(T["w"]) * z(T["hyb"])
top10 = lambda s, idx: np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)
rv = lambda s: float((top10(s, idx_v) == gv[:, None]).any(1).mean())
t0 = time.time()


def review_z(queries, src, idx):
    """review-to-review BM25 of each query against the review set of every item in src.
    Returns the z-score (over all review sets) at the candidate positions (0 for items without reviews),
    the item mask, and the item whose review set scores best."""
    b = BM25(3.0, 1.0).fit([query_text(q) for q in src])
    qm = b.query_matrix([query_text(q) for q in queries], "log")
    item = np.array([pos[q["item_id"]] for q in src])
    mem = np.zeros(N, bool)
    mem[item] = True
    col = np.zeros(N, int)
    col[item] = np.arange(len(item))
    ZR = np.zeros(idx.shape, np.float32)
    best = np.zeros(len(queries), int)
    for s in range(0, len(queries), 1000):
        m = (qm[s:s + 1000] @ b.W).toarray()
        zr = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
        c = idx[s:s + 1000]
        ZR[s:s + 1000] = np.where(mem[c], np.take_along_axis(zr, col[c], 1), 0)
        best[s:s + 1000] = item[m.argmax(1)]
    return ZR, mem, best


def current_rule(queries, src, idx, meta, rev_w=1.0):
    """final_fuse.py as it is now: one list, + rev_w * z(BM25 over item text with the train reviews appended)."""
    r = {q["item_id"]: query_text(q) for q in src}
    b = BM25(3.0, 1.0).fit([item_text(it, ["store", "features", "description"]) + " " + r.get(it["item_id"], "")
                            for it in cat])
    qm = b.query_matrix([query_text(q) for q in queries], "log")
    rs = np.zeros(idx.shape, np.float32)
    for s in range(0, len(queries), 1000):
        rs[s:s + 1000] = np.take_along_axis((qm[s:s + 1000] @ b.W).toarray(), idx[s:s + 1000], 1)
    return meta + rev_w * z(rs)


def lsm(x, mask, t):
    """log-softmax over the masked candidates of each row"""
    x = np.where(mask, x / t, -np.inf)
    mx = x.max(1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0)
    return x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-30)


def merged(meta, ZR, mc, p, w, t):
    return np.where(mc, np.log(p) + lsm(meta + w * ZR, mc, t), np.log(1 - p) + lsm(meta, ~mc, t))


def split(meta, ZR, mc, idx, k, w=0.5):
    a = np.take_along_axis(idx, np.argsort(-np.where(mc, meta + w * ZR, -1e9), 1), 1)[:, :k]
    b = np.take_along_axis(idx, np.argsort(-np.where(mc, -1e9, meta), 1), 1)[:, :10 - k]
    return np.hstack([a, b])


ZRv, mem18, best_v = review_z(va, tr, idx_v)          # val: memory = the 18k train-split items (val gold never among them)
ZRt18, _, best_t18 = review_z(test, tr, idx_t)        # test against the same 18k memory: comparable with val
ZRt, mem20, best_t = review_z(test, full, idx_t)      # test: memory = all 20k train items (what a submission uses)
mv, mt = mem18[idx_v], mem20[idx_t]
print(f"review scores done ({time.time() - t0:.0f}s)")

# ---- 1. label-free counts: how often does a train item come out on top, and does the review match agree?
print(f"\n[1] {SCORES}, meta = z(CE) + w z(hybrid), no review term. catalog share of train items: 18k {mem18.mean():.3f}, 20k {mem20.mean():.3f}")
for name, meta, idx, mem, best in (("val  (18k memory)", meta_v, idx_v, mem18, best_v), ("test (18k memory)", meta_t, idx_t, mem18, best_t18),
                                   ("test (20k memory)", meta_t, idx_t, mem20, best_t)):
    m10 = top10(meta, idx)
    print(f"  {name}: rank-1 is a train item {mem[m10[:, 0]].mean():.3f} | train items among the 100 candidates {mem[idx].mean():.3f}"
          f" | best review match == meta rank-1 {(best == m10[:, 0]).mean():.4f} | in meta top-10 {(best[:, None] == m10).any(1).mean():.4f}"
          f" | in the candidates {(best[:, None] == idx).any(1).mean():.4f}")

# ---- 2. val = non-memory queries: what does each rule give them?
sB = np.where(mv, -1e9, meta_v)
o = np.take_along_axis(idx_v, np.argsort(-sB, 1), 1)
print("\n[2] val R@k, k=1..10, train-split items removed: " + " ".join(f"{float((o[:, :k] == gv[:, None]).any(1).mean()):.3f}" for k in range(1, 11)))
o = np.take_along_axis(idx_v, np.argsort(-meta_v, 1), 1)
print("    val R@k, k=1..10, full list               : " + " ".join(f"{float((o[:, :k] == gv[:, None]).any(1).mean()):.3f}" for k in range(1, 11)))
gin = idx_v == gv[:, None]
t = float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(meta_v, ~mv, t)[gin].mean()))
print(f"    temperature fitted on val (gold among the non-train candidates): t = {t:.1f}")
print(f"    no review term {rv(meta_v):.4f} | perfect routing (train-split items removed) {rv(sB):.4f}")
cur_v = current_rule(va, tr, idx_v, meta_v)
cur_t = current_rule(test, full, idx_t, meta_t)
print(f"    current rule (one list, + 1.0 z(review-augmented BM25)): val R@10 {rv(cur_v):.4f}"
      f" | test: rank-1 is a train item {mem20[top10(cur_t, idx_t)[:, 0]].mean():.3f}, train items in the top-10 {mem20[top10(cur_t, idx_t)].sum(1).mean():.2f}")
for w in (0.25, 0.5):
    print(f"    one list, meta + {w} * review-to-review z: val R@10 {rv(meta_v + w * ZRv):.4f}")

# ---- 3. two-case rule: val R@10 = what a non-memory query gets; test: how many train items reach the top-10
qids = [q["query_id"] for q in test]
print("\n[3] two-case rule")
for p in (0.3, 0.4, 0.5):
    for w in (0.25, 0.5, 1.0):
        tt = top10(merged(meta_t, ZRt, mt, p, w, t), idx_t)
        ntr = mem20[tt].sum(1)
        print(f"    p={p} w={w}: val R@10 {rv(merged(meta_v, ZRv, mv, p, w, t)):.4f} | test top-10 holds {ntr.mean():.2f} train items"
              f" (10th-90th pct {np.percentile(ntr, 10):.0f}-{np.percentile(ntr, 90):.0f}), rank-1 is a train item {mem20[tt[:, 0]].mean():.3f}")
        if (p, w) in ((0.4, 0.5), (0.4, 1.0), (0.4, 0.25), (0.5, 0.5), (0.3, 0.5)):
            write_submission(f"{DST}/2021190616_tc_p{p}_w{w}.csv", qids, ids[tt].tolist())
for k in (3, 5):
    sv = split(meta_v, ZRv, mv, idx_v, k)
    print(f"    fixed split {k} train + {10 - k} non-train (w=0.5): val R@10 {float((sv == gv[:, None]).any(1).mean()):.4f}")
    write_submission(f"{DST}/2021190616_tc_split{k}.csv", qids, ids[split(meta_t, ZRt, mt, idx_t, k)].tolist())
print(f"done ({time.time() - t0:.0f}s), CSVs in {DST}")
