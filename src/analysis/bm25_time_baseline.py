"""BM25 candidates in the score-file format of final_fuse.py, for baselines without any neural model.

Writes outputs/cands/bm25only_{val,test}_scores.npz: the BM25 top-100 of every query (k1=3, b=1, log query weights,
the chosen BM25 baseline) with ce = hyb = BM25 score and w = 0, so final_fuse.py's meta score is z(BM25). The review
timestamps (and the other review fields) can then be added with the same two-case rule as in the final method:

  python src/analysis/bm25_time_baseline.py
  python src/final_fuse.py --scores bm25only --tag bm25_time --zr_w 0 --time_w 0.5 --time_model mix --hub --primary none
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bm25 import BM25  # noqa: E402
from utils import item_text, load_data, query_text, set_seed, train_val_split, write_submission  # noqa: E402


def search(bm, queries, depth):
    qm = bm.query_matrix([query_text(q) for q in queries], "log")
    idx = np.zeros((len(queries), depth), np.int32)
    sc = np.zeros((len(queries), depth), np.float32)
    for s in range(0, len(queries), 1000):
        m = (qm[s:s + 1000] @ bm.W).toarray()
        top = np.argpartition(-m, depth, 1)[:, :depth]
        v = np.take_along_axis(m, top, 1)
        o = np.argsort(-v, 1, kind="stable")
        idx[s:s + 1000], sc[s:s + 1000] = np.take_along_axis(top, o, 1), np.take_along_axis(v, o, 1)
    return idx, sc


def main(args):
    set_seed()
    catalog, train, test = load_data(args.data_dir)
    _, val = train_val_split(train)
    ids = np.array([c["item_id"] for c in catalog])
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    bm = BM25(3.0, 1.0).fit([it["title"] + " " + item_text(it, ["store", "features", "description"]) for it in catalog])
    out = Path(args.out_dir)
    for name, qs in (("val", val), ("test", test)):
        idx, sc = search(bm, qs, args.depth)
        np.savez(out / "cands" / f"bm25only_{name}_scores.npz", idx=idx, ce=sc, hyb=sc, w=0.0, depth=args.depth)
        if name == "val":
            g = np.array([pos[q["item_id"]] for q in val])[:, None]
            print(f"BM25 val: R@10 {(idx[:, :10] == g).any(1).mean():.4f}, R@{args.depth} {(idx == g).any(1).mean():.4f}")
        else:
            write_submission(out / "submissions" / f"{args.student_id}_bm25only.csv", [q["query_id"] for q in qs],
                             ids[idx[:, :10]].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--depth", type=int, default=100)
    main(p.parse_args())
