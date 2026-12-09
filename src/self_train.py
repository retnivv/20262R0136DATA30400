"""Self-training with pseudo labels on the unlabelled val/test reviews (up to N rounds).

Round 0  : the pipeline without pseudo labels
           hybrid (BM25 + a fine-tuned bi-encoder) -> cross-encoder scores the top-k
Round r  : 1. pick pseudo labels from round r-1's scores: the rank-1 item of a val/test query is
              kept when CE alone and hybrid alone agree on it, its margin over rank 2 is at least m,
              and no more confident query picked the same item. m is the smallest value whose
              precision on val (where the gold item is known) reaches --target (default 90%).
           2. fine-tune a new bi-encoder from bert-base-uncased on train + pseudo pairs
              (from scratch every round, and the pseudo set is re-picked every round, so early
              mistakes are not carried over)
           3. hybrid with the new bi-encoder, then the round-0 cross-encoder rescores the top-k
           4. stop when the val R@10 of the pipeline does not improve
Final    : the cross-encoder is retrained on train + the pseudo set picked from the best round,
           over that round's candidates, comparing rerank depths (--final_depths) on val.

Val queries go through exactly the same steps as test queries (they can get pseudo labels too),
so val R@10 measures what the method does on test. The val gold items are only used to set the
threshold and to score each round. Every step is a call of the usual scripts, so each round
leaves its own logs, checkpoints and Kaggle files (2021190616_st_r<r>_{bi,hyb,ce}.csv).

  python src/self_train.py --data_dir data --rounds 3 --target 0.9
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pseudo_label_analysis import signals, unique_mask
from utils import load_data, smoke_subset, train_val_split


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[{(time.time() - t0) / 60:.1f} min]", flush=True)


def pick_pseudo(out, name, val, test, gold_val, target, min_val):
    """Pseudo labels from <name>_{val,test}_scores.npz -> JSON list, plus stats."""
    vd = np.load(out / "cands" / f"{name}_val_scores.npz")
    td = np.load(out / "cands" / f"{name}_test_scores.npz")
    w = float(vd["w"])
    v, t = signals(vd, w), signals(td, w)
    correct = v["top1"] == gold_val
    uv, ut = unique_mask(v["top1"], v["margin"]), unique_mask(t["top1"], t["margin"])
    base_v = v["agree_ce"] & v["agree_hyb"] & uv
    base_t = t["agree_ce"] & t["agree_hyb"] & ut
    chosen = None
    for m in np.arange(0, 12.01, 0.25):
        mv = base_v & (v["margin"] >= m)
        if mv.sum() < min_val:
            break
        if correct[mv].mean() >= target:
            chosen = float(m)
            break
    if chosen is None:
        print(f"no margin reaches {target:.0%} precision on val with >= {min_val} queries -> no pseudo labels")
        rows, stats = [], {"margin": None}
    else:
        mv, mt = base_v & (v["margin"] >= chosen), base_t & (t["margin"] >= chosen)
        # one query per item across val + test together
        rows, taken = [], set()
        cand = [("val", i, v["margin"][i], v["top1"][i]) for i in np.where(mv)[0]] + \
               [("test", i, t["margin"][i], t["top1"][i]) for i in np.where(mt)[0]]
        for split, i, marg, item in sorted(cand, key=lambda x: -x[2]):
            if item in taken:
                continue
            taken.add(item)
            qs = val if split == "val" else test
            rows.append({"query_id": qs[i]["query_id"], "item_pos": int(item), "split": split,
                         "margin": round(float(marg), 3)})
        n_val = sum(r["split"] == "val" for r in rows)
        prec = float(correct[mv].mean())
        stats = {"margin": chosen, "val_precision": prec, "val_labels": n_val,
                 "test_labels": len(rows) - n_val, "expected_wrong_test": round((len(rows) - n_val) * (1 - prec))}
        print(f"pseudo labels: margin >= {chosen} -> val precision {prec:.1%}, "
              f"{n_val} val + {len(rows) - n_val} test queries (~{stats['expected_wrong_test']} wrong on test)")
    return rows, stats


def main(args):
    out = Path(args.out_dir)
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    if args.limit:
        catalog, train, val, test = smoke_subset(catalog, train, val, test, args.limit)
    item_ids = [it["item_id"] for it in catalog]
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    gold_val = np.array([pos_of[q["item_id"]] for q in val])
    (out / "pseudo").mkdir(parents=True, exist_ok=True)

    py = [sys.executable, str(Path(__file__).parent)]
    common = ["--data_dir", args.data_dir, "--out_dir", args.out_dir, "--student_id", args.student_id]
    if args.limit:
        common += ["--limit", str(args.limit)]

    def script(name):
        return [py[0], str(Path(py[1]) / name)]

    def pipeline(r, bi_ckpt):
        hyb, ce = f"st_r{r}_hyb", f"st_r{r}_ce"
        run(script("hybrid.py") + common + ["--ckpt", bi_ckpt, "--name", hyb])
        cmd = script("rerank.py") + common + ["--init", args.ce_init, "--cands", hyb, "--name", ce,
                                              "--zero_shot", "--depths", *map(str, args.depths)]
        if args.ce_ckpt:
            cmd += ["--ckpt_in", args.ce_ckpt]
        run(cmd)
        h = json.loads((out / "logs" / f"{hyb}_result.json").read_text())
        c = json.loads((out / "logs" / f"{ce}_result.json").read_text())
        return {"hybrid_R@10": h["R@10"], "R@10": c["R@10"], "R@1": c["R@1"], "w": c["w"], "depth": c["depth"]}

    summary = {"args": vars(args), "rounds": []}
    sum_path = out / "logs" / "self_train_summary.json"

    def save():
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        sum_path.write_text(json.dumps(summary, indent=2))

    # ---- round 0: no pseudo labels
    res = pipeline(0, args.bi_ckpt)
    summary["rounds"].append({"round": 0, "bi_ckpt": args.bi_ckpt, **res})
    save()
    print(f"[self-train] round 0  hybrid R@10={res['hybrid_R@10']:.4f}  pipeline R@10={res['R@10']:.4f}", flush=True)
    best_r, best = 0, (res["R@10"], res["R@1"])

    for r in range(1, args.rounds + 1):
        rows, stats = pick_pseudo(out, f"st_r{r - 1}_ce", val, test, gold_val, args.target, args.min_val)
        if not rows:
            break
        pseudo = out / "pseudo" / f"round{r}.json"
        pseudo.write_text(json.dumps([{**x, "item_id": item_ids[x["item_pos"]]} for x in rows], indent=1))
        bi = f"st_r{r}_bi"
        run(script("finetune.py") + common + ["--model", args.bi_init, "--loss", "listwise", "--n_neg", str(args.bi_neg),
                                              "--epochs", str(args.epochs), "--patience", str(args.patience),
                                              "--bs", str(args.bi_bs), "--pseudo", str(pseudo), "--name", bi])
        bi_val = json.loads((out / "logs" / f"{bi}.json").read_text())
        bi_best = max(bi_val["val"], key=lambda e: (e["R@10"], e["R@1"]))
        res = pipeline(r, str(out / "ckpt" / bi))
        summary["rounds"].append({"round": r, "pseudo": stats, "bi_R@10": bi_best["R@10"],
                                  "bi_best_epoch": bi_val.get("best_epoch"), **res})
        save()
        print(f"[self-train] round {r}  pseudo {stats['val_labels']}+{stats['test_labels']}  "
              f"bi R@10={bi_best['R@10']:.4f}  hybrid R@10={res['hybrid_R@10']:.4f}  "
              f"pipeline R@10={res['R@10']:.4f}", flush=True)
        if (res["R@10"], res["R@1"]) > best:
            best_r, best = r, (res["R@10"], res["R@1"])
        else:
            print(f"[self-train] no val gain over round {best_r} -> stop", flush=True)
            break

    summary["best_round"] = best_r
    save()
    print(f"[self-train] best round {best_r}: pipeline val R@10={best[0]:.4f}", flush=True)
    if args.skip_final:
        return

    # ---- final: retrain the cross-encoder with the pseudo labels picked from the best round
    rows, stats = pick_pseudo(out, f"st_r{best_r}_ce", val, test, gold_val, args.target, args.min_val)
    final = out / "pseudo" / "final.json"
    final.write_text(json.dumps([{**x, "item_id": item_ids[x["item_pos"]]} for x in rows], indent=1))
    run(script("rerank.py") + common + ["--init", args.ce_init, "--cands", f"st_r{best_r}_hyb",
                                        "--name", "st_final", "--epochs", str(args.ce_epochs),
                                        "--eval_every_epoch", "--pseudo", str(final),
                                        "--depths", *map(str, args.final_depths)])
    c = json.loads((out / "logs" / "st_final_result.json").read_text())
    summary["final"] = {"cands": f"st_r{best_r}_hyb", "pseudo": stats, **{k: c[k] for k in ("R@10", "R@1", "w", "depth")}}
    save()
    print(f"[self-train] final cross-encoder: val R@10={c['R@10']:.4f} (depth {c['depth']}, w {c['w']})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--target", type=float, default=0.9, help="val precision the pseudo labels must reach")
    p.add_argument("--min_val", type=int, default=100, help="the threshold must keep at least this many val queries")
    p.add_argument("--bi_init", default="bert-base-uncased", help="every round's bi-encoder starts from this")
    p.add_argument("--bi_ckpt", default="outputs/ckpt/ft_bert_listwise_neg3_ep8",
                   help="round-0 bi-encoder (fine-tuned without pseudo labels; its hybrid is the best one)")
    p.add_argument("--bi_neg", type=int, default=3,
                   help="BM25 hard negatives per query when retraining the bi-encoder (same as --bi_ckpt)")
    p.add_argument("--ce_init", default="bert-base-uncased")
    p.add_argument("--ce_ckpt", default="outputs/ckpt/rerank_bert/model.pt",
                   help="cross-encoder used to score every round (trained without pseudo labels)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--bi_bs", type=int, default=32, help="bi-encoder batch size (32 = same as the baseline runs)")
    p.add_argument("--depths", type=int, nargs="+", default=[30], help="rerank depth inside the rounds")
    p.add_argument("--final_depths", type=int, nargs="+", default=[30, 50, 100], help="depths compared at the end")
    p.add_argument("--ce_epochs", type=int, default=2)
    p.add_argument("--skip_final", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="tiny run for checking the code on CPU")
    main(p.parse_args())
