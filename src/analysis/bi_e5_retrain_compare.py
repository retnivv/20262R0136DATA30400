"""How close does a second training of the e5 bi-encoder come to the first? (after src/analysis/bi_e5_retrain_local.sh)

first run:  outputs/cands/hybrid_e5_*.npz, outputs/cands/final_ce_e5_dapt_*_scores.npz   (AWS L4, 2026-12-15)
second run: outputs/re/cands/hybrid_e5_*.npz                                              (laptop RTX 4060)

  cands   val recall and the overlap of the two candidate lists (CPU)
  score   cross-encoder scores for the second run's candidates with the SAME final cross-encoder checkpoint
          (outputs/ckpt/final_ce_e5_dapt/model.pt): a pair that is also in the first run's list keeps its stored
          score (a pair is scored on its own: chunk scores of [review chunk, item text] pooled by logsumexp, as in
          src/rerank.py), only the new pairs are scored. Writes outputs/re/cands/final_ce_e5_dapt_{val,test}_scores.npz.
          --check N first scores N stored val pairs again and prints the difference to the stored scores.
  final   compares two submission files (top-10 lists)

usage (repo root): python src/analysis/bi_e5_retrain_compare.py cands | score [--check 200] | final A.csv B.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from utils import item_text, load_data, set_seed, train_val_split  # noqa: E402

OLD, NEW, CE, INIT = Path("outputs"), Path("outputs/re"), "final_ce_e5_dapt", "outputs/ckpt/dapt_bert"
Q_BUDGET, MAX_LEN, EVAL_BS = 320, 512, 64   # the cross-encoder settings of run_final.sh


def data():
    catalog, full, test = load_data("data")
    _, val = train_val_split(full)
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    return catalog, val, test, np.array([pos[q["item_id"]] for q in val])


def cands():
    catalog, val, test, gv = data()
    for split in ("val", "test"):
        a, b = np.load(OLD / "cands" / f"hybrid_e5_{split}.npz"), np.load(NEW / "cands" / f"hybrid_e5_{split}.npz")
        ia, ib = a["idx"], b["idx"]
        assert a["qids"].tolist() == b["qids"].tolist()
        print(f"{split}: alpha first {float(a['alpha'])} / second {float(b['alpha'])}")
        for k in (10, 30, 100):
            inter = np.array([len(np.intersect1d(x[:k], y[:k])) for x, y in zip(ia, ib)])
            line = f"  top-{k}: shared items {inter.mean():.2f} of {k} ({inter.mean() / k:.1%}), identical sets {np.mean(inter == k):.1%}"
            if split == "val":
                line += f" | R@{k} first {(ia[:, :k] == gv[:, None]).any(1).mean():.4f}, second {(ib[:, :k] == gv[:, None]).any(1).mean():.4f}"
            print(line)
        print(f"  rank 1 identical {np.mean(ia[:, 0] == ib[:, 0]):.1%}")
        for name, s in (("dense", "dense_raw"),):
            da = np.take_along_axis(ia, np.argsort(-a[s].astype(np.float32), 1, kind="stable")[:, :10], 1)
            db = np.take_along_axis(ib, np.argsort(-b[s].astype(np.float32), 1, kind="stable")[:, :10], 1)
            inter = np.array([len(np.intersect1d(x, y)) for x, y in zip(da, db)])
            print(f"  bi-encoder alone, top-10 inside the list: shared {inter.mean():.2f} of 10")


def scorer():
    import torch
    from transformers import AutoTokenizer
    from rerank import CrossEncoder
    set_seed()
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    tok = AutoTokenizer.from_pretrained(INIT)
    model = CrossEncoder(INIT).to(dev)
    model.load_state_dict(torch.load(OLD / "ckpt" / CE / "model.pt", map_location=dev, weights_only=True))
    model.eval()
    print(f"cross-encoder {CE} on {dev}, head on " + ("pooled [CLS]" if model.use_pooler else "[CLS]"), flush=True)

    def pack(q):  # = rerank.py pack_reviews
        chunks, cur, n = [], [], 0
        for r in q["reviews"]:
            t = tok.tokenize(r["text"])[:Q_BUDGET]
            if cur and n + len(t) > Q_BUDGET:
                chunks.append(" ".join(cur)); cur, n = [], 0
            if t:
                cur.append(tok.convert_tokens_to_string(t)); n += len(t)
        if cur or not chunks:
            chunks.append(" ".join(cur))
        return chunks

    @torch.no_grad()
    def score(queries, itext, pairs):
        """pairs: list of (query row, item index) -> one score per pair"""
        qc = {}
        fq, fi, starts = [], [], []
        for qi, c in pairs:
            if qi not in qc:
                qc[qi] = pack(queries[qi])
            starts.append(len(fq))
            fq += qc[qi]
            fi += [itext[c]] * len(qc[qi])
        print(f"  {len(pairs):,} pairs, {len(fq):,} chunk-item pairs", flush=True)
        order = np.argsort([len(a) + len(b) for a, b in zip(fq, fi)])
        res = np.empty(len(fq), np.float32)
        t0 = time.time()
        for n, s in enumerate(range(0, len(fq), EVAL_BS)):
            i = order[s:s + EVAL_BS]
            b = tok([fq[j] for j in i], [fi[j] for j in i], max_length=MAX_LEN, truncation="only_second", padding=True,
                    return_tensors="pt")
            b = {k: v.to(dev) for k, v in b.items()}
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    res[i] = model(b).float().cpu().numpy()
            else:
                res[i] = model(b).float().cpu().numpy()
            if (n + 1) % 200 == 0:
                print(f"  scored {s + len(i):,}/{len(fq):,} ({time.time() - t0:.0f}s)", flush=True)
        st = np.array(starts)
        m = np.maximum.reduceat(res, st)
        return (np.log(np.add.reduceat(np.exp(res - np.repeat(m, np.diff(np.append(st, len(res))))), st)) + m).astype(np.float32)

    return score


def score(check):
    catalog, val, test, gv = data()
    itext = [item_text(it) for it in catalog]
    sc = scorer()
    if check:
        Z = np.load(OLD / "cands" / f"{CE}_val_scores.npz")
        rng = np.random.default_rng(0)
        rows, cols = rng.integers(0, len(val), check), rng.integers(0, Z["idx"].shape[1], check)
        got = sc(val, itext, [(int(r), int(Z["idx"][r, c])) for r, c in zip(rows, cols)])
        d = np.abs(got - Z["ce"][rows, cols])
        print(f"check: {check} stored val pairs scored again: mean |difference| {d.mean():.4f}, max {d.max():.4f} "
              f"(stored scores: std {Z['ce'].std():.2f})", flush=True)
    for split, queries in (("val", val), ("test", test)):
        Z = np.load(OLD / "cands" / f"{CE}_{split}_scores.npz")
        C = np.load(NEW / "cands" / f"hybrid_e5_{split}.npz")
        idx = C["idx"]
        a = float(C["alpha"])
        hyb = (a * C["bm25"] + (1 - a) * C["dense"]).astype(np.float32)
        ce = np.full(idx.shape, np.nan, np.float32)
        zi, zc = Z["idx"], Z["ce"]  # read once: indexing the npz file inside the loop reads the whole array every time
        for i in range(len(idx)):
            old = dict(zip(zi[i].tolist(), zc[i].tolist()))
            ce[i] = [old.get(c, np.nan) for c in idx[i].tolist()]
        miss = np.argwhere(np.isnan(ce))
        print(f"{split}: {len(miss):,} of {idx.size:,} pairs are new ({len(miss) / idx.size:.1%})", flush=True)
        if len(miss):
            ce[miss[:, 0], miss[:, 1]] = sc(queries, itext, [(int(r), int(idx[r, c])) for r, c in miss])
        np.savez(NEW / "cands" / f"{CE}_{split}_scores.npz", idx=idx, ce=ce, hyb=hyb, w=float(Z["w"]), depth=idx.shape[1])
        if split == "val":
            z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
            for w in (0.0, 0.5, 1.0, 2.0):
                top = np.take_along_axis(idx, np.argsort(-(z(ce) + w * z(hyb)), 1)[:, :10], 1)
                print(f"  val R@10, CE + {w} hybrid: {(top == gv[:, None]).any(1).mean():.4f}")


def final(fa, fb):
    A, B = ([r[1:] for r in list(csv.reader(open(f)))[1:]] for f in (fa, fb))
    inter = np.array([len(set(x) & set(y)) for x, y in zip(A, B)])
    print(f"{fa} vs {fb}: {len(A):,} rows | rank 1 identical {np.mean([x[0] == y[0] for x, y in zip(A, B)]):.1%} | "
          f"shared items in the top-10 {inter.mean():.2f} | identical sets {np.mean(inter == 10):.1%} | "
          f"identical rows {np.mean([x == y for x, y in zip(A, B)]):.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cands", "score", "final"])
    p.add_argument("files", nargs="*")
    p.add_argument("--check", type=int, default=0)
    a = p.parse_args()
    {"cands": cands, "score": lambda: score(a.check), "final": lambda: final(*a.files)}[a.mode]()
