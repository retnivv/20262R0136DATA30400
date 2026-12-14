"""Hybrid retrieval: BM25 + a fine-tuned bi-encoder (finetune.py), fused with per-query z-scores.

score = alpha * z(bm25) + (1 - alpha) * z(dense), alpha picked on the val split.
Besides the usual submission, it saves the top-N candidates (with both scores) for every
train / val / test query to outputs/cands/, which rerank.py reads.

Query modes (see finetune.py): the checkpoint folder's retriever.json says how the bi-encoder was trained
(query_mode, max lengths, tau) and is used as is; --query_mode etc. override it. Checkpoints saved before
retriever.json existed (e.g. ft_bert_listwise_neg3_ep8) fall back to the original setting: concat, 384 / 256.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bm25 import BM25
from finetune import RETRIEVER_KEYS, Retriever
from utils import (item_text, load_data, query_text, save_predictions, set_seed, smoke_subset,
                   topk_from_scores, train_val_split, write_submission)


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def hit_rates(top, gold, ks):
    return {k: float((top[:, :k] == gold[:, None]).any(axis=1).mean()) for k in ks}


def retriever_config(args):
    cfg = {"query_mode": "concat", "q_max_len": 384, "r_max_len": 128, "c_budget": 320,
           "p_max_len": 256, "tau": 0.05}
    saved = Path(args.ckpt) / "retriever.json"
    if saved.exists():
        cfg.update(json.loads(saved.read_text()))
    cfg.update({k: getattr(args, k) for k in RETRIEVER_KEYS if getattr(args, k) is not None})
    print(f"retriever setting ({'from ' + str(saved) if saved.exists() else 'default'}"
          f"{', with overrides' if any(getattr(args, k) is not None for k in RETRIEVER_KEYS) else ''}): {cfg}")
    return SimpleNamespace(model=args.ckpt, eval_bs=args.eval_bs, **cfg)


def main(args):
    set_seed()
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    if args.limit:
        catalog, train, val, test = smoke_subset(catalog, train, val, test, args.limit)
    item_ids = np.array([it["item_id"] for it in catalog])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    out = Path(args.out_dir)

    t0 = time.time()
    bm25 = BM25(args.k1, args.b).fit([item_text(it) for it in catalog])
    print(f"bm25 index ({time.time() - t0:.0f}s)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = retriever_config(args)
    prefix = args.prefix or getattr(cfg, "prefix", "none")  # retriever.json of an e5 checkpoint says "e5"
    ret = Retriever(cfg, device)
    ret.qp, ret.pp = ("query: ", "passage: ") if prefix == "e5" else ("", "")
    print(f"text prefixes: {prefix}")
    t0 = time.time()
    item_emb = ret.encode_items(catalog)
    print(f"items encoded with {args.ckpt} ({time.time() - t0:.0f}s)")

    def score_batches(queries):
        qb = bm25.query_matrix([query_text(q) for q in queries], "log")
        qe = ret.encode_queries(queries)
        if ret.multi():
            # review_lse / chunks: several vectors per query, pooled per item on the GPU (same order, same batches)
            dense = ret.full_scores(qe, item_emb, batch=args.batch)
        else:
            dense = (qe[s:s + args.batch] @ item_emb.T for s in range(0, len(queries), args.batch))
        for s, d in zip(range(0, len(queries), args.batch), dense):
            yield (qb[s:s + args.batch] @ bm25.W).toarray(), d

    # ---- pick alpha on val
    ks = [k for k in (10, 30, 50, 100) if k <= args.n_cand]
    gold_val = np.array([pos_of[q["item_id"]] for q in val])
    zb, zd = map(np.vstack, zip(*[(zscore(b), zscore(d)) for b, d in score_batches(val)]))

    def report(name, s):
        r = hit_rates(topk_from_scores(s, max(ks)), gold_val, ks)
        print(f"[val] {name:<16}" + "  ".join(f"R@{k}={v:.4f}" for k, v in r.items()), flush=True)
        return r[10]

    report("bm25", zb)
    report("dense", zd)
    best = max(args.alphas, key=lambda a: report(f"hybrid a={a}", a * zb + (1 - a) * zd))
    print(f"chosen alpha = {best}")
    del zb, zd

    # ---- candidates for every split
    (out / "cands").mkdir(parents=True, exist_ok=True)

    def candidates(split, queries):
        parts = {"idx": [], "bm25": [], "dense": [], "bm25_raw": [], "dense_raw": []}
        for b, d in score_batches(queries):
            zb, zd = zscore(b), zscore(d)
            top = topk_from_scores(best * zb + (1 - best) * zd, args.n_cand)
            rows = np.arange(len(top))[:, None]
            for key, arr in (("bm25", zb), ("dense", zd), ("bm25_raw", b), ("dense_raw", d)):
                parts[key].append(arr[rows, top].astype(np.float16))
            parts["idx"].append(top.astype(np.int32))
        parts = {k: np.vstack(v) for k, v in parts.items()}
        np.savez_compressed(out / "cands" / f"{args.name}_{split}.npz", alpha=best,
                            qids=np.array([q["query_id"] for q in queries]), **parts)
        return parts["idx"]

    t0 = time.time()
    val_top = candidates("val", val)
    r = hit_rates(val_top, gold_val, ks)
    print(f"[val] {args.name} alpha={best}  R@1={hit_rates(val_top, gold_val, [1])[1]:.4f}  "
          + "  ".join(f"R@{k}={v:.4f}" for k, v in r.items()))
    save_predictions(out / f"{args.name}_val_top10.json", [q["query_id"] for q in val],
                     item_ids[val_top[:, :10]].tolist())
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}_result.json").write_text(json.dumps(
        {"alpha": best, "R@1": hit_rates(val_top, gold_val, [1])[1], **{f"R@{k}": v for k, v in r.items()}}, indent=2))
    if args.skip_test:
        return
    test_top = candidates("test", test)
    qids = [q["query_id"] for q in test]
    save_predictions(out / f"{args.name}_test_top10.json", qids, item_ids[test_top[:, :10]].tolist())
    if not args.limit:
        write_submission(out / "submissions" / f"{args.student_id}_{args.name}.csv", qids,
                         item_ids[test_top[:, :10]].tolist())
    candidates("train", train)  # negatives for the cross-encoder
    print(f"candidates saved to {out / 'cands'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default="hybrid_bert")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--ckpt", default="outputs/ckpt/ft_bert_listwise_neg3_ep8", help="fine-tuned bi-encoder folder")
    p.add_argument("--prefix", choices=["none", "e5"], default=None,
                   help="query:/passage: prefixes of e5 checkpoints (default: what the checkpoint's retriever.json says)")
    p.add_argument("--k1", type=float, default=3.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    p.add_argument("--n_cand", type=int, default=100)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="tiny run for checking the code on CPU")
    # override the checkpoint's retriever.json (or the old default); leave unset normally
    p.add_argument("--query_mode", choices=["concat", "mean", "review_lse", "chunks"], default=None)
    p.add_argument("--q_max_len", type=int, default=None)
    p.add_argument("--r_max_len", type=int, default=None)
    p.add_argument("--c_budget", type=int, default=None)
    p.add_argument("--p_max_len", type=int, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--skip_test", action="store_true")
    main(p.parse_args())
