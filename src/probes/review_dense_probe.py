# Dense review-to-review matching as the train-side score of the two-case rule (2026-12-12).
# two_case_probe.py showed that the merge rule is not the bottleneck: the review-to-review BM25 does not rank the right
# train item high enough among the train candidates. Here the same fine-tuned bi-encoder that retrieves items
# (shared encoder, reviews of a query -> one vector) encodes the review set of every test query and of every train item;
# the cosine between two review sets, z-scored over all train review sets, replaces or joins the BM25 z-score.
# The encoder was trained on review -> item pairs, not on review -> review pairs (limitation).
# Val gold is never a train-split item: val R@10 is what a non-memory query gets; the memory side needs the leaderboard.
# Label-free check of the matcher: how often its best match is the model's rank-1, on test against val (val = chance level).
# usage: python src/probes/review_dense_probe.py --out OUT --dst DST [--ckpt outputs/ckpt/ft_bert_listwise_neg3_ep8]
#   OUT = outputs dir holding cands/<scores>_{val,test}_scores.npz. GPU: ~40k review sets of <= 384 tokens.
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--out", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--ckpt", default="outputs/ckpt/ft_bert_listwise_neg3_ep8")
ap.add_argument("--scores", default="final_ce")
ap.add_argument("--eval_bs", type=int, default=128)
ap.add_argument("--p", type=float, nargs="*", default=[0.5])
ap.add_argument("--t", type=float, default=1.2, help="temperature of the merge (two_case_probe.py fits it on val)")
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N val / test queries, 10 N memory items")
ap.add_argument("--cpu", action="store_true", help="smoke test without the GPU")
ap.add_argument("--units", choices=["concat", "chunks"], default="concat",
                help="concat: one vector per review set, cut at q_max_len. chunks: whole reviews packed into chunks of <= c_budget tokens, nothing cut")
ap.add_argument("--c_budget", type=int, default=382, help="chunks: tokens per chunk (the checkpoint was trained on inputs of <= 384)")
ap.add_argument("--agg", choices=["mm", "mv", "lse"], default="mm",
                help="chunks: mm = mean over the chunks of one set of the best-matching chunk of the other set, both directions averaged; mv = cosine of the mean chunk vectors (= average over all chunk pairs); lse = as mm with a soft maximum (log-mean-exp at --agg_tau)")
ap.add_argument("--agg_tau", type=float, default=0.05, help="lse: temperature on the cosine scale (0.05 = the training temperature of the bi-encoder); small -> mm, large -> mv")
ap.add_argument("--emb_cache", default=None, help="npz file to keep / reuse the review-set vectors")
ap.add_argument("--tag", default="", help="inserted in the output file names")
A = ap.parse_args()
sys.path.insert(0, A.repo + "/src")
import torch
from bm25 import BM25
from finetune import Retriever
from utils import load_data, query_text, set_seed, train_val_split, write_submission

set_seed()
cat, full, test = load_data(A.repo + "/data")
tr, va = train_val_split(full)
V = np.load(f"{A.out}/cands/{A.scores}_val_scores.npz")
T = np.load(f"{A.out}/cands/{A.scores}_test_scores.npz")
idx_v, idx_t = V["idx"], T["idx"]
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
meta_v = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
meta_t = z(T["ce"]) + float(T["w"]) * z(T["hyb"])
if A.limit:
    va, test, tr = va[:A.limit], test[:A.limit], tr[:10 * A.limit]
    full = tr + va
    idx_v, idx_t, meta_v, meta_t = idx_v[:A.limit], idx_t[:A.limit], meta_v[:A.limit], meta_t[:A.limit]
N = len(cat)
ids = np.array([c["item_id"] for c in cat])
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
Path(A.dst).mkdir(parents=True, exist_ok=True)

# ---- encode review sets with the bi-encoder (query side)
cfg = {"query_mode": "concat", "q_max_len": 384, "r_max_len": 128, "c_budget": 320, "p_max_len": 256, "tau": 0.05}
saved = Path(A.ckpt) / "retriever.json"
if saved.exists():
    cfg.update(json.loads(saved.read_text()))
cfg.update({"query_mode": A.units, "c_budget": A.c_budget} if A.units == "chunks" else {"query_mode": "concat"})
device = "cuda" if torch.cuda.is_available() and not A.cpu else "cpu"
t0 = time.time()
E = {}  # name -> (unit vectors, index of the review set each vector belongs to); one unit per set in concat mode
if A.emb_cache and Path(A.emb_cache).exists() and not A.limit:
    Z = np.load(A.emb_cache)
    E = {n: (Z[n + "_emb"], Z[n + "_own"]) for n in ("val", "test", "full")}
    print(f"review-set vectors from {A.emb_cache}")
else:
    ret = Retriever(SimpleNamespace(model=A.ckpt, eval_bs=A.eval_bs, **cfg), device)
    for name, qs in (("val", va), ("test", test), ("full", full)):
        r = ret.encode_queries(qs)
        E[name] = (r[0].astype(np.float32), np.asarray(r[1])) if A.units == "chunks" else (r.astype(np.float32), np.arange(len(qs)))
        print(f"encoded {name}: {E[name][0].shape[0]} units for {len(qs)} review sets ({time.time() - t0:.0f}s, {device}, {cfg})", flush=True)
    del ret
    if device == "cuda":
        torch.cuda.empty_cache()
    if A.emb_cache and not A.limit:
        np.savez(A.emb_cache, **{n + "_emb": E[n][0] for n in E}, **{n + "_own": E[n][1] for n in E})
if A.units == "chunks" and A.agg == "mv":  # mean chunk vector of each set
    for n in list(E):
        emb, own = E[n]
        m = np.zeros((own.max() + 1, emb.shape[1]), np.float32)
        np.add.at(m, own, emb)
        E[n] = (m / np.linalg.norm(m, axis=1, keepdims=True), np.arange(len(m)))
row = {q["query_id"]: i for i, q in enumerate(full)}
emb, own = E["full"]
cnt = np.bincount(own)
start = np.cumsum(cnt) - cnt
keep = np.array([row[q["query_id"]] for q in tr])
E["tr"] = (emb[np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])], np.repeat(np.arange(len(keep)), cnt[keep]))
print("units per review set: " + ", ".join(f"{n} {len(E[n][1]) / (E[n][1].max() + 1):.2f}" for n in E))


def dense_rows(q, m):
    """set-to-set score: for every unit of one set the best cosine among the units of the other set, averaged over
    the units, both directions averaged. With one unit per set this is the plain cosine."""
    Eq, oq = E[q]
    Em, om = E[m]
    cq, cm = np.bincount(oq), np.bincount(om)
    qs, ms = np.concatenate([[0], np.cumsum(cq)]), np.cumsum(cm) - cm

    def rows(s, e):
        e = min(e, len(cq))
        sim = Eq[qs[s]:qs[e]] @ Em.T
        loc = qs[s:e] - qs[s]
        if A.agg == "lse":  # soft maximum over the units of the other set: tau * log(mean(exp(sim / tau)))
            ex = np.exp(sim / A.agg_tau)
            best_m = A.agg_tau * np.log(np.add.reduceat(ex, ms, axis=1) / cm[None, :])
            best_q = A.agg_tau * np.log(np.add.reduceat(ex, loc, axis=0) / cq[s:e, None])
        else:
            best_m, best_q = np.maximum.reduceat(sim, ms, axis=1), np.maximum.reduceat(sim, loc, axis=0)
        q2m = np.add.reduceat(best_m, loc, axis=0) / cq[s:e, None]
        m2q = np.add.reduceat(best_q, ms, axis=1) / cm[None, :]
        return (q2m + m2q) / 2
    return rows


def at_candidates(score_rows, src, idx):
    """score_rows(s, e) -> (queries s..e, len(src)) scores. Returns the z-score (over all review sets) at the
    candidate positions (0 for items without reviews), the item mask and the best-matching item per query."""
    item = np.array([pos[q["item_id"]] for q in src])
    mem = np.zeros(N, bool)
    mem[item] = True
    col = np.zeros(N, int)
    col[item] = np.arange(len(item))
    Z = np.zeros(idx.shape, np.float32)
    best = np.zeros(len(idx), int)
    for s in range(0, len(idx), 1000):
        m = score_rows(s, s + 1000)
        zr = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
        c = idx[s:s + 1000]
        Z[s:s + 1000] = np.where(mem[c], np.take_along_axis(zr, col[c], 1), 0)
        best[s:s + 1000] = item[m.argmax(1)]
    return Z, mem, best


def bm25_rows(queries, src):
    b = BM25(3.0, 1.0).fit([query_text(q) for q in src])
    qm = b.query_matrix([query_text(q) for q in queries], "log")
    return lambda s, e: (qm[s:e] @ b.W).toarray()


Zb_v, mem18, bb_v = at_candidates(bm25_rows(va, tr), tr, idx_v)
Zb_t, mem20, bb_t = at_candidates(bm25_rows(test, full), full, idx_t)
Zb_t18, _, bb_t18 = at_candidates(bm25_rows(test, tr), tr, idx_t)
Zd_v, _, bd_v = at_candidates(dense_rows("val", "tr"), tr, idx_v)
Zd_t, _, bd_t = at_candidates(dense_rows("test", "full"), full, idx_t)
Zd_t18, _, bd_t18 = at_candidates(dense_rows("test", "tr"), tr, idx_t)
mv, mt = mem18[idx_v], mem20[idx_t]
top10 = lambda s, idx: np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)
rv = lambda s: float((top10(s, idx_v) == gv[:, None]).any(1).mean())
print(f"review scores done ({time.time() - t0:.0f}s)")

# ---- 1. label-free quality of the matcher (18k memory on both sides, so val and test are comparable)
print("\n[1] best review match vs the model without review term (meta): val = chance level, test - val = real matches found")
m10v, m10t = top10(meta_v, idx_v), top10(meta_t, idx_t)
for name, bv, bt in (("BM25 ", bb_v, bb_t18), ("dense", bd_v, bd_t18)):
    a = [(bv == m10v[:, 0]).mean(), (bt == m10t[:, 0]).mean(), (bv[:, None] == m10v).any(1).mean(), (bt[:, None] == m10t).any(1).mean()]
    print(f"  {name}: == meta rank-1  val {a[0]:.4f} test {a[1]:.4f} (gap {a[1] - a[0]:+.4f}) | in meta top-10  val {a[2]:.4f} test {a[3]:.4f} (gap {a[3] - a[2]:+.4f})")
print(f"  BM25 and dense agree on the best match: val {(bb_v == bd_v).mean():.4f} test {(bb_t18 == bd_t18).mean():.4f}")


# ---- 2. two-case rule with each train-side score
def lsm(x, mask, t):
    x = np.where(mask, x / t, -np.inf)
    mx = x.max(1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0)
    return x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-30)


def merged(sA, sB, mc, p, t):
    return t * np.where(mc, np.log(p) + lsm(sA, mc, t), np.log(1 - p) + lsm(sB, ~mc, t))


def inv_softmax(s, idx, tau, lam):
    e = np.exp(s / tau - (s / tau).max())
    col = np.bincount(idx.ravel(), weights=e.ravel(), minlength=N)
    return s / tau - lam * np.log(col[idx] + 1e-30)


qids = [q["query_id"] for q in test]
print("\n[2] two-case rule. val R@10 = non-memory side | test: train items in the top-10, rank-1 is a train item")
for p in A.p:
    for name, wb, wd in (("b0.5", 0.5, 0), ("d0.25", 0, 0.25), ("d0.5", 0, 0.5), ("d1.0", 0, 1.0),
                         ("d2.0", 0, 2.0), ("b0.5_d0.25", 0.5, 0.25), ("b0.5_d0.5", 0.5, 0.5), ("b0.25_d0.5", 0.25, 0.5),
                         ("b0.5_d1.0", 0.5, 1.0), ("b0.5_d2.0", 0.5, 2.0)):
        sv = merged(meta_v + wb * Zb_v + wd * Zd_v, meta_v, mv, p, A.t)
        st = merged(meta_t + wb * Zb_t + wd * Zd_t, meta_t, mt, p, A.t)
        for hub in (None, (2.0, 0.5)):
            if hub:
                sv2 = inv_softmax(np.vstack([sv, st]), np.vstack([idx_v, idx_t]), *hub)[:len(sv)]
                st2 = inv_softmax(st, idx_t, *hub)
            else:
                sv2, st2 = sv, st
            tt = top10(st2, idx_t)
            full_name = f"tc_{A.tag + '_' if A.tag else ''}p{p}_{name}" + ("_t2" if hub else "")
            print(f"  {full_name:26s} val R@10 {rv(sv2):.4f} | {mem20[tt].sum(1).mean():.2f}, {mem20[tt[:, 0]].mean():.3f}")
            if not A.limit:
                write_submission(f"{A.dst}/2021190616_{full_name}.csv", qids, ids[tt].tolist())
print(f"done ({time.time() - t0:.0f}s), CSVs in {A.dst}")
