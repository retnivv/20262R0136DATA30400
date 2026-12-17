"""Pseudo labels from one cross-encoder run (run_final.sh, step "pseudo").

Reads outputs/cands/<scores>_{val,test}_scores.npz written by rerank.py (without --skip_test) and keeps
the rank-1 item of a val/test query when (same rule as self_train.py, which this calls):
  - the CE alone and the hybrid alone both put the same item first,
  - its margin over rank 2 (final z-score) is at least m, m = the smallest value whose rank-1 precision
    on val reaches --target (val gold items are only used to set m),
  - no more confident query picked the same item (train has one query per item).
Only predicted items are used; no test label is known or estimated.

  python src/pick_pseudo.py --scores final_teacher --out outputs/pseudo/final_teacher.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from self_train import pick_pseudo
from utils import load_data, set_seed, train_val_split


def main(args):
    set_seed()
    out = Path(args.out_dir)
    catalog, train, test = load_data(args.data_dir)
    _, val = train_val_split(train)
    item_ids = [it["item_id"] for it in catalog]
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    gold_val = np.array([pos_of[q["item_id"]] for q in val])
    rows, stats = pick_pseudo(out, args.scores, val, test, gold_val, args.target, args.min_val)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([{**x, "item_id": item_ids[x["item_pos"]]} for x in rows], indent=1)
    if dst.exists() and dst.read_text() == text:
        print(f"{dst} unchanged (same pseudo labels), not rewritten")  # keeps a finished final CE valid
    else:
        dst.write_text(text)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{dst.stem}_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {len(rows):,} pseudo labels -> {dst}  {stats}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--scores", required=True, help="rerank.py --name of the run that scored val + test")
    p.add_argument("--out", required=True, help="JSON file for rerank.py --pseudo")
    p.add_argument("--target", type=float, default=0.9, help="val precision the pseudo labels must reach")
    p.add_argument("--min_val", type=int, default=100, help="the threshold must keep at least this many val queries")
    main(p.parse_args())
