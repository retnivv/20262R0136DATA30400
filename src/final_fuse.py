"""Last step of run_final.sh: fuse the final scores and write the Kaggle files.

Over the candidates the final cross-encoder scored (outputs/cands/<scores>_test_scores.npz):
  1. base   = z(CE) + w z(hybrid) + rev_w z(review BM25)
     w is the hybrid weight rerank.py picked on val. review BM25 = BM25 (k1=3, b=1) over store + features +
     description (no title: the setting of src/probes/fuse_probe.py behind Kaggle 0.73270, kept as is) with the
     5 train reviews appended to each train item (train items are the answers of train queries; test answers
     can be train items too, TA 11-15). Test only: no val gold item has train reviews, so val cannot measure
     it. rev_w = 1.0 was picked on the Kaggle public board from 1 / 2 / 4 (0.73270 / 0.72817 / 0.70339),
     so it is the one setting not chosen on val (docs/decision_log.md D3).
  2. hubness reduction (inverted softmax over the test pool):
        s' = s / tau - lam * log( sum over test queries whose candidates include the item of exp(s / tau) )
     An item that many test queries rank high is pushed down. Train gold items are all distinct; if test was
     built the same way, an item answers at most one test query (assumption, not checkable without labels).
     Uses the test reviews and model scores only, never a test label.
Val check (printed): the same transform with the pool = val + test, base without the review term.

Writes outputs/submissions/<id>_<tag>.csv (the --primary setting), <id>_<tag>_nohub.csv and
<id>_<tag>_t<tau>_l<lam>.csv for every --hub setting, plus top-10 JSON files for the case studies.

  python src/final_fuse.py --scores final_ce --tag final --rev_w 1.0 --hub 4:0.5 2:0.5 --primary 4:0.5
  python src/final_fuse.py --scores final_teacher --tag clean --hub --primary none   (no test-pool step)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from bm25 import BM25
from utils import item_text, load_data, query_text, save_predictions, train_val_split, write_submission


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def inv_softmax(s, idx, n_items, tau, lam):
    e = np.exp(s / tau - (s / tau).max())
    col = np.bincount(idx.ravel(), weights=e.ravel(), minlength=n_items)
    return s / tau - lam * np.log(col[idx] + 1e-30)


def top10(s, idx):
    return np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)


def main(args):
    out = Path(args.out_dir)
    sub = out / "submissions"
    sub.mkdir(parents=True, exist_ok=True)
    catalog, full_train, test = load_data(args.data_dir)  # every train query (incl. the val split) gives reviews
    _, val = train_val_split(full_train)
    ids = np.array([c["item_id"] for c in catalog])
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    gv = np.array([pos[q["item_id"]] for q in val])
    T = np.load(out / "cands" / f"{args.scores}_test_scores.npz")
    V = np.load(out / "cands" / f"{args.scores}_val_scores.npz")
    idx_t, idx_v, w = T["idx"], V["idx"], float(T["w"])
    print(f"{args.scores}: depth {idx_t.shape[1]}, hybrid weight w={w} (picked on val), review BM25 weight {args.rev_w}")

    # review-augmented BM25 over the test candidates
    rv = {q["item_id"]: query_text(q) for q in full_train}
    b = BM25(3.0, 1.0).fit([item_text(it, ["store", "features", "description"]) + " " + rv.get(it["item_id"], "")
                            for it in catalog])
    qm = b.query_matrix([query_text(x) for x in test], "log")
    rs = np.zeros(idx_t.shape, np.float32)
    for s in range(0, len(test), 1000):
        rs[s:s + 1000] = np.take_along_axis((qm[s:s + 1000] @ b.W).toarray(), idx_t[s:s + 1000], 1)
    pair_t = z(T["ce"]) + w * z(T["hyb"])
    base_t = pair_t + args.rev_w * z(rs)
    base_v = z(V["ce"]) + float(V["w"]) * z(V["hyb"])

    is_train = np.isin(ids, list(rv))
    qids = [q["query_id"] for q in test]
    report = {"tag": args.tag, "scores": args.scores, "depth": int(idx_t.shape[1]), "w": w, "rev_w": args.rev_w, "runs": []}

    def describe(name, top, val_r10):
        c = np.bincount(top[:, 0], minlength=len(catalog))
        row = {"name": name, "val_R@10": round(float(val_r10), 4),
               "test_rank1_shared": round(float((c[top[:, 0]] > 1).mean()), 3),
               "test_rank1_train_item": round(float(is_train[top[:, 0]].mean()), 3)}
        report["runs"].append(row)
        print(f"{name:18s} val R@10 {row['val_R@10']:.4f} | test rank-1 shared by >1 query "
              f"{row['test_rank1_shared']:.3f}, rank-1 is a train item {row['test_rank1_train_item']:.3f}")

    files = {}
    tb = top10(base_t, idx_t)
    describe("no hubness", tb, (top10(base_v, idx_v) == gv[:, None]).any(1).mean())
    files["none"] = sub / f"{args.student_id}_{args.tag}_nohub.csv"
    write_submission(files["none"], qids, ids[tb].tolist())
    save_predictions(out / f"{args.tag}_nohub_test_top10.json", qids, ids[tb].tolist())
    save_predictions(out / f"{args.tag}_val_top10.json", [q["query_id"] for q in val], ids[top10(base_v, idx_v)].tolist())

    pool_idx = np.vstack([idx_v, idx_t])
    pool_s = np.vstack([base_v, pair_t])
    tops = {}
    for tau, lam in args.hub:
        key = f"{tau:g}:{lam:g}"
        sv = inv_softmax(pool_s, pool_idx, len(catalog), tau, lam)[:len(val)]
        tt = top10(inv_softmax(base_t, idx_t, len(catalog), tau, lam), idx_t)
        describe(f"tau {tau:g} lam {lam:g}", tt, (top10(sv, idx_v) == gv[:, None]).any(1).mean())
        files[key] = sub / f"{args.student_id}_{args.tag}_t{tau:g}_l{lam:g}.csv"
        write_submission(files[key], qids, ids[tt].tolist())
        tops[key] = tt

    if args.primary not in files:
        raise SystemExit(f"--primary {args.primary} is not one of: none, " + ", ".join(k for k in files if k != "none"))
    shutil.copyfile(files[args.primary], sub / f"{args.student_id}_{args.tag}.csv")
    if args.primary != "none":
        save_predictions(out / f"{args.tag}_test_top10.json", qids, ids[tops[args.primary]].tolist())
    report["primary"] = args.primary
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.tag}_fuse.json").write_text(json.dumps(report, indent=2))
    print(f"{args.student_id}_{args.tag}.csv = {files[args.primary].name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--scores", default="final_ce", help="rerank.py --name of the final cross-encoder")
    p.add_argument("--tag", default="final", help="output names: <student_id>_<tag>*.csv")
    p.add_argument("--rev_w", type=float, default=1.0, help="weight of the review-augmented BM25 (test only)")
    p.add_argument("--hub", nargs="*", default=["4:0.5", "2:0.5"], help="tau:lam settings of the hubness reduction")
    p.add_argument("--primary", default="4:0.5", help="setting copied to <id>_<tag>.csv ('none' = no hubness)")
    a = p.parse_args()
    a.hub = [tuple(map(float, h.split(":"))) for h in a.hub]
    main(a)
