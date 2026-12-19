"""Learning-to-rank combiner (CPU): one gradient-boosted model scores every (query, candidate) row
from the scores we already have plus "review memory" scores (train reviews attached to train items).

Candidates = hybrid top-100 (BM25 + fine-tuned BERT) + top-20 items by review memory.
Features per row:
  metadata side : BM25 raw / z over the catalog, dense (FT BERT) raw, hybrid score + rank, CE (st_final) raw / z / rank,
                  CE of the 11-29 reranker (top-30 only)
  memory side   : has memory, BM25 query reviews <-> memory reviews (raw, z over memory items, rank),
                  BM25 against metadata + memory appended
  query level   : best memory z, memory margin (1st - 2nd), best metadata z, query length
Missing values (e.g. no CE score for an item outside the top-100) stay NaN; the model handles them.

Training data: the 2,000 val queries (never used to train the bi-encoder or the CE, except 282 pseudo-labelled ones,
reported separately). Val gold items never have train reviews, so memory is simulated as in
src/probes/review_memory_sim.py: reviews 1-2 of 40% of the val gold items and of every train-split item become memory,
and reviews 3-5 are the query on the memory side. 5-fold cross-validation over val queries, then one model on all
val queries for test.

Test variants (memory = all 20k train items):
  sim  : memory = reviews 1-2 of each train item, memory-side query = test reviews 3-5 (same shape as training)
  full : memory = all 5 reviews, memory-side query = all 5 test reviews (more text, scores shift from training)

usage: python src/ltr_fuse.py --data_dir data --res_dir <outputs dir with cands/ and pseudo/> [--out_dir outputs]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from bm25 import BM25  # noqa: E402
from utils import item_text, load_data, load_json, set_seed, train_val_split, write_submission  # noqa: E402

N_MEM_CANDS = 20
txt = lambda rs: " ".join(r["text"] for r in rs)
z = lambda x: (x - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-6)


def bm25_scan(bm, queries, cols, k=0, with_rank=False, batch=500):
    """BM25 scores of `queries` over all docs of `bm`.
    Returns raw and z (over all docs) scores at the doc positions `cols` (-1 = missing -> NaN),
    their rank among all docs (if with_rank), the z of the best and 2nd-best doc per query,
    and the top-k doc positions."""
    q = bm.query_matrix(queries, "log")
    raw = np.full(cols.shape, np.nan, np.float32)
    zz = np.full(cols.shape, np.nan, np.float32)
    rk = np.full(cols.shape, np.nan, np.float32)
    best = np.zeros((len(queries), 2), np.float32)
    topk = np.zeros((len(queries), k), np.int64)
    for s in range(0, len(queries), batch):
        S = (q[s:s + batch] @ bm.W).toarray()
        mu, sd = S.mean(1, keepdims=True), S.std(1, keepdims=True) + 1e-6
        c = cols[s:s + batch]
        ok = c >= 0
        g = np.take_along_axis(S, np.where(ok, c, 0), 1)
        raw[s:s + batch] = np.where(ok, g, np.nan)
        zz[s:s + batch] = np.where(ok, (g - mu) / sd, np.nan)
        if with_rank:
            Ss = np.sort(S, 1)
            for r in range(len(S)):
                rk[s + r] = np.where(ok[r], S.shape[1] - np.searchsorted(Ss[r], g[r], side="right"), np.nan)
        best[s:s + batch] = (np.sort(np.partition(S, -2, axis=1)[:, -2:], 1)[:, ::-1] - mu) / sd
        if k:
            topk[s:s + batch] = np.argpartition(-S, k, axis=1)[:, :k]
    return raw, zz, rk, best, topk


def gather(npz_idx, values, cand):
    """values[r, j] belongs to item npz_idx[r, j]; return it for every item in cand[r] (NaN if absent)."""
    out = np.full(cand.shape, np.nan, np.float32)
    for r in range(len(cand)):
        order = np.argsort(npz_idx[r])
        si = npz_idx[r][order]
        p = np.searchsorted(si, cand[r])
        p = np.clip(p, 0, len(si) - 1)
        hit = (si[p] == cand[r]) & (cand[r] >= 0)
        out[r, hit] = values[r][order][p[hit]]
    return out


def build(split, queries, mem_items, mem_texts, mem_queries, hyb, fin, ce0, catalog, bm_meta, meta_texts):
    t0 = time.time()
    n = len(catalog)
    mem_pos = -np.ones(n, np.int64)
    mem_pos[mem_items] = np.arange(len(mem_items))
    bm_mem = BM25(1.2, 0.75).fit(mem_texts)
    # memory top-20 -> extra candidates
    _, _, _, mbest, mtop = bm25_scan(bm_mem, mem_queries, -np.ones((len(queries), 1), np.int64), k=N_MEM_CANDS)
    cand = np.concatenate([hyb["idx"].astype(np.int64), mem_items[mtop]], 1)
    for r in range(len(cand)):                       # drop duplicates (keep the first occurrence)
        _, first = np.unique(cand[r], return_index=True)
        dup = np.ones(cand.shape[1], bool)
        dup[first] = False
        cand[r, dup] = -1
    valid = cand >= 0
    F = {}
    F["mem_raw"], F["mem_z"], F["mem_rank"], _, _ = bm25_scan(
        bm_mem, mem_queries, np.where(valid, mem_pos[np.maximum(cand, 0)], -1), with_rank=True)
    F["has_mem"] = np.where(valid, (mem_pos[np.maximum(cand, 0)] >= 0).astype(np.float32), np.nan)
    F["q_mem_best"] = np.repeat(mbest[:, :1], cand.shape[1], 1)
    F["q_mem_margin"] = np.repeat(mbest[:, :1] - mbest[:, 1:], cand.shape[1], 1)
    qtext = [txt(q["reviews"]) for q in queries]
    F["meta_raw"], F["meta_z"], _, mtb, _ = bm25_scan(bm_meta, qtext, cand)
    F["q_meta_margin"] = np.repeat(mtb[:, :1] - mtb[:, 1:], cand.shape[1], 1)
    F["q_len"] = np.repeat(np.array([[len(t.split())] for t in qtext], np.float32), cand.shape[1], 1)
    app_docs = list(meta_texts)
    for i, t in zip(mem_items, mem_texts):
        app_docs[i] = app_docs[i] + " " + t
    F["app_raw"], F["app_z"], _, _, _ = bm25_scan(BM25(3.0, 1.0).fit(app_docs), qtext, cand)
    F["dense_raw"] = gather(hyb["idx"], hyb["dense_raw"].astype(np.float32), cand)
    F["hyb"] = gather(fin["idx"], fin["hyb"], cand)
    F["hyb_rank"] = gather(hyb["idx"], np.tile(np.arange(100, dtype=np.float32), (len(cand), 1)), cand)
    ce = fin["ce"]
    F["ce_raw"] = gather(fin["idx"], ce, cand)
    F["ce_z"] = gather(fin["idx"], z(ce), cand)
    F["ce_rank"] = gather(fin["idx"], np.argsort(np.argsort(-ce, 1), 1).astype(np.float32), cand)
    F["ce0_raw"] = gather(ce0["idx"], ce0["ce"], cand)
    F["final"] = gather(fin["idx"], z(ce) + float(fin["w"]) * z(fin["hyb"]), cand)
    print(f"[{split}] features built: {len(cand)} queries x {cand.shape[1]} candidates ({time.time() - t0:.0f}s)")
    return cand, valid, F


META = ["meta_raw", "meta_z", "q_meta_margin", "q_len", "dense_raw", "hyb", "hyb_rank", "ce_raw", "ce_z", "ce_rank",
        "ce0_raw", "final"]
MEM = ["has_mem", "mem_raw", "mem_z", "mem_rank", "q_mem_best", "q_mem_margin", "app_raw", "app_z"]
# "robust" set: only scores, no flag that says "this item has memory" (on val that flag almost means "train-split item,
# never the answer", which is false on test), memory z = 0 for items without memory, all effects forced to be
# increasing, top-100 candidates only
ROBUST = ["final", "ce_z", "hyb", "meta_z", "dense_raw", "app_z", "mem_z0"]


def matrix(F, names, valid):
    return np.stack([F[k][valid] for k in names], 1)


def model(names=None):
    mono = [1] * len(names) if names == ROBUST else None
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=42, monotonic_cst=mono)


def rank_r10(score, cand, gold):
    s = np.where(np.isnan(score), -np.inf, score)
    top = np.take_along_axis(cand, np.argsort(-s, 1)[:, :10], 1)
    return (top == gold[:, None]).any(1)


def main(args):
    set_seed()
    catalog, train, test = load_data(args.data_dir)
    tr, va = train_val_split(train)
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    item_ids = np.array([c["item_id"] for c in catalog])
    gold = np.array([pos[q["item_id"]] for q in va])
    res = Path(args.res_dir) / "cands"
    L = lambda f: dict(np.load(res / f))
    meta_texts = [item_text(c) for c in catalog]
    bm_meta = BM25(3.0, 1.0).fit(meta_texts)

    # ---- val with simulated memory
    has = np.array([random.Random(42 + i).random() < 0.4 for i in range(len(va))])
    mem = {pos[q["item_id"]]: txt(q["reviews"][:2]) for q in tr}
    for i, q in enumerate(va):
        if has[i]:
            mem[gold[i]] = txt(q["reviews"][:2])
    mi = np.array(sorted(mem))
    cand, valid, F = build("val", va, mi, [mem[i] for i in mi], [txt(q["reviews"][2:]) for q in va],
                           L("hybrid_bert_val.npz"), L("st_final_val_scores.npz"), L("rerank_bert_val_scores.npz"),
                           catalog, bm_meta, meta_texts)
    y = (cand == gold[:, None])[valid].astype(int)
    groups = np.repeat(np.arange(len(va)), valid.sum(1))
    pseudo = {r["query_id"] for r in load_json(Path(args.res_dir) / "pseudo" / "final.json") if r["split"] == "val"}
    clean = np.array([q["query_id"] not in pseudo for q in va])
    F["mem_z0"] = np.nan_to_num(F["mem_z"], nan=0.0)
    top100 = valid & (np.arange(cand.shape[1]) < 100)[None, :]
    print(f"[val] gold in candidates: hybrid top-100 {(cand[:, :100] == gold[:, None]).any(1).mean():.4f}, "
          f"with memory top-{N_MEM_CANDS} {np.array([g in c for g, c in zip(gold, cand)]).mean():.4f} "
          f"(gold has memory: {np.array([g in c for g, c in zip(gold[has], cand[has])]).mean():.4f})")

    results = {}

    def show(name, hit):
        results[name] = {"all": float(hit.mean()), "gold_has_memory": float(hit[has].mean()),
                         "gold_no_memory": float(hit[~has].mean()), "non_pseudo_queries": float(hit[clean].mean())}
        r = results[name]
        print(f"{name:42s} R@10 all {r['all']:.4f} | gold has memory {r['gold_has_memory']:.4f} | "
              f"none {r['gold_no_memory']:.4f} | non-pseudo {r['non_pseudo_queries']:.4f}")

    show("final z(ce) + 2 z(hyb) (current best)", rank_r10(F["final"], cand, gold))
    show("final + 1.0 z(appended BM25) (Kaggle 0.73270)", rank_r10(F["final"] + z(np.where(np.isnan(F["final"]), np.nan, F["app_raw"])), cand, gold))

    def cv(names, mask=valid):
        X = matrix(F, names, mask)
        yy = (cand == gold[:, None])[mask].astype(int)
        gg = np.repeat(np.arange(len(va)), mask.sum(1))
        p = np.zeros(len(yy))
        for f_tr, f_te in GroupKFold(5).split(X, yy, gg):
            p[f_te] = model(names).fit(X[f_tr], yy[f_tr]).predict_proba(X[f_te])[:, 1]
        S = np.full(cand.shape, np.nan)
        S[mask] = p
        return S

    show("LTR, metadata-side features only", rank_r10(cv(META), cand, gold))
    show("LTR, all features", rank_r10(cv(META + MEM), cand, gold))
    show("LTR, robust (scores only, monotone, top-100)", rank_r10(cv(ROBUST, top100), cand, gold))

    # ---- test
    out = Path(args.out_dir)
    qids = [q["query_id"] for q in test]
    T = dict(hyb=L("hybrid_bert_test.npz"), fin=L("st_final_test_scores.npz"), ce0=L("rerank_bert_test_scores.npz"))
    tmi = np.array(sorted(pos[q["item_id"]] for q in train))
    by_pos = {pos[q["item_id"]]: q for q in train}
    for variant in args.variants:
        if variant == "sim":
            mt, mq = [txt(by_pos[i]["reviews"][:2]) for i in tmi], [txt(q["reviews"][2:]) for q in test]
        else:
            mt, mq = [txt(by_pos[i]["reviews"]) for i in tmi], [txt(q["reviews"]) for q in test]
        tc, tv, TF = build(f"test/{variant}", test, tmi, mt, mq, T["hyb"], T["fin"], T["ce0"], catalog, bm_meta,
                           meta_texts)
        TF["mem_z0"] = np.nan_to_num(TF["mem_z"], nan=0.0)
        t100 = tv & (np.arange(tc.shape[1]) < 100)[None, :]
        for tag, names in args.sets:
            if tag == "meta" and variant != args.variants[0]:
                continue
            fm, tm = (top100, t100) if tag == "robust" else (valid, tv)
            m = model(names).fit(matrix(F, names, fm), (cand == gold[:, None])[fm].astype(int))
            S = np.full(tc.shape, -np.inf)
            S[tm] = m.predict_proba(matrix(TF, names, tm))[:, 1]
            top = np.take_along_axis(tc, np.argsort(-S, 1)[:, :10], 1)
            name = f"ltr_{tag}" if tag == "meta" else f"ltr_{tag}_{variant}"
            write_submission(out / "submissions" / f"{args.student_id}_{name}.csv", qids, item_ids[top].tolist())
            print(f"[test] wrote {name}: rank-1 is a train item {np.isin(top[:, 0], tmi).mean():.3f}")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "ltr_fuse_result.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--res_dir", default="outputs", help="outputs/ of the AWS run (cands/*.npz, pseudo/final.json)")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--variants", nargs="+", default=["sim", "full"])
    p.add_argument("--feature_sets", nargs="+", default=["meta", "all", "robust"])
    a = p.parse_args()
    a.sets = [(t, {"meta": META, "all": META + MEM, "robust": ROBUST}[t]) for t in a.feature_sets]
    main(a)
