"""How many test queries can get a pseudo label, and how often would it be right?

Uses the saved scores of the best pipeline (hybrid top-30 rescored by the cross-encoder,
final score z(ce) + w * z(hybrid)). Confidence signals are computed the same way on val
(where the gold item is known) and on test; val tells how precise each threshold is,
test tells how many queries pass it. No test label is used.

  python src/pseudo_label_analysis.py --scores rerank_bert --w 2.0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from utils import load_data, train_val_split


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def signals(d, w):
    s = zscore(d["ce"]) + w * zscore(d["hyb"])
    order = np.argsort(-s, axis=1)
    top = np.take_along_axis(d["idx"], order, axis=1)
    ss = np.take_along_axis(s, order, axis=1)
    p = np.exp(ss - ss[:, :1])
    return {
        "top1": top[:, 0],
        "margin": ss[:, 0] - ss[:, 1],                      # gap between rank 1 and rank 2
        "prob": 1.0 / p.sum(axis=1),                         # softmax share of rank 1 over the 30
        "agree_ce": d["idx"][np.arange(len(s)), d["ce"].argmax(1)] == top[:, 0],    # CE alone picks the same item
        "agree_hyb": d["idx"][np.arange(len(s)), d["hyb"].argmax(1)] == top[:, 0],  # hybrid alone picks the same item
    }


def unique_mask(top1, conf):
    # an item picked as rank 1 by several queries keeps only the most confident query
    # (train has one query per item, so at most one of them can be right if test is the same)
    keep = np.zeros(len(top1), bool)
    best = {}
    for i in np.argsort(-conf):
        if top1[i] not in best:
            best[top1[i]] = i
            keep[i] = True
    return keep


def main(args):
    _, train, test = load_data(args.data_dir)
    _, val = train_val_split(train)
    item_ids = np.array([it["item_id"] for it in load_data(args.data_dir)[0]])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    gold = np.array([pos_of[q["item_id"]] for q in val])

    cands = Path(args.out_dir) / "cands"
    v = signals(np.load(cands / f"{args.scores}_val_scores.npz"), args.w)
    t = signals(np.load(cands / f"{args.scores}_test_scores.npz"), args.w)
    correct = v["top1"] == gold
    n_val, n_test = len(gold), len(t["top1"])
    print(f"val R@1 of the pipeline: {correct.mean():.4f} ({correct.sum()}/{n_val})")
    print(f"test queries: {n_test:,}\n")

    rows = []

    def report(name, mv, mt):
        prec = correct[mv].mean() if mv.any() else float("nan")
        se = np.sqrt(prec * (1 - prec) / max(mv.sum(), 1))
        k = int(mt.sum())
        rows.append({"rule": name, "val_cov": float(mv.mean()), "val_prec": float(prec),
                     "test_n": k, "test_expected_correct": int(round(k * prec))})
        print(f"{name:<40} val cover {mv.mean():6.1%}  precision {prec:6.1%} (+-{se:4.1%})  "
              f"-> test {k:6,} labels, ~{k * prec:6,.0f} right / ~{k * (1 - prec):5,.0f} wrong")

    print("== margin (rank1 - rank2 of the final z-score)")
    for th in args.margins:
        report(f"margin >= {th}", v["margin"] >= th, t["margin"] >= th)
    print("\n== softmax share of rank 1")
    for th in args.probs:
        report(f"prob >= {th}", v["prob"] >= th, t["prob"] >= th)
    print("\n== agreement (CE alone and hybrid alone pick the same rank-1 item)")
    av = v["agree_ce"] & v["agree_hyb"]
    at = t["agree_ce"] & t["agree_hyb"]
    report("agree", av, at)
    for th in args.margins[:4]:
        report(f"agree & margin >= {th}", av & (v["margin"] >= th), at & (t["margin"] >= th))
    print("\n== + one query per item (drop less confident duplicates of the same rank-1 item)")
    uv, ut = unique_mask(v["top1"], v["margin"]), unique_mask(t["top1"], t["margin"])
    print(f"   rank-1 item shared with another query: val {1 - uv.mean():.1%}, test {1 - ut.mean():.1%}")
    for th in args.margins[:4]:
        report(f"agree & margin >= {th} & unique", av & (v["margin"] >= th) & uv, at & (t["margin"] >= th) & ut)

    # precision by margin bin (calibration curve for the report)
    print("\n== precision by margin bin (val)")
    edges = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v["margin"] >= lo) & (v["margin"] < hi)
        mt = (t["margin"] >= lo) & (t["margin"] < hi)
        print(f"   [{lo:4.2f}, {hi:4.2f})  val n={m.sum():4d} precision {correct[m].mean() if m.any() else float('nan'):6.1%}"
              f"   test n={mt.sum():5d}")

    out = Path(args.out_dir) / f"pseudo_label_analysis_{args.scores}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--scores", default="rerank_bert", help="outputs/cands/<name>_{val,test}_scores.npz from rerank.py")
    p.add_argument("--w", type=float, default=2.0, help="hybrid weight chosen on val by rerank.py")
    p.add_argument("--margins", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    p.add_argument("--probs", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    main(p.parse_args())
