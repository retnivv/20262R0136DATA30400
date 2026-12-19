"""Does the product category help? Quick CPU check with TF-IDF classifiers.

Two classifiers over the leaf categories of category_taxonomy.txt, both trained on the train
split only (the 2,000 val queries and their items are held out):
  query classifier : 5 reviews -> category          (train queries + their category_path)
  item classifier  : title/store/features/description -> category
                     (the train gold items; every other catalog item gets a predicted category)
Items whose category is known (train-split gold items) keep their true category.

The category score of a (query, item) pair is how much the two category distributions agree,
  cat(q, i) = log( sum_c p_q(c) * p_i(c) ),
computed at the leaf level and at coarser levels of the path. It is added to the saved scores:
  hybrid top-100 :  z(hybrid) + w * z(cat)          -> R@10, and R@30 / R@50 (what the reranker sees)
  final top-30   :  z(ce) + 2 z(hybrid) + w * z(cat) -> R@10
w is picked on one half of val and scored on the other half (and the other way round), so the
reported gain is not tuned on the queries it is measured on.

  python src/category_signal.py --data_dir data
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from utils import SEED, item_text, load_data, query_text, set_seed, train_val_split


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def recall(top, gold, k):
    return float((top[:, :k] == gold[:, None]).any(1).mean())


def rank(idx, s):
    return np.take_along_axis(idx, np.argsort(-s, axis=1), axis=1)


def fit_proba(x_tr, y_tr, x_all, n_cls, name):
    t0 = time.time()
    clf = SGDClassifier(loss="log_loss", alpha=args.reg, max_iter=30, tol=1e-4,
                        random_state=SEED, n_jobs=-1)
    clf.fit(x_tr, y_tr)
    p = np.zeros((x_all.shape[0], n_cls), np.float32)
    p[:, clf.classes_] = clf.predict_proba(x_all)
    print(f"{name}: fit + predict {time.time() - t0:.0f}s", flush=True)
    return p


def level_matrix(paths, depth):
    """leaf -> coarse class (first `depth` path parts) as a 0/1 matrix (n_leaf, n_coarse)."""
    keys = [" > ".join(p.split(" > ")[:depth]) for p in paths]
    uniq = {k: j for j, k in enumerate(dict.fromkeys(keys))}
    m = np.zeros((len(paths), len(uniq)), np.float32)
    m[np.arange(len(paths)), [uniq[k] for k in keys]] = 1
    return m


def main():
    set_seed()
    catalog, train, _ = load_data(args.data_dir)
    train, val = train_val_split(train)
    paths = [l.strip() for l in open(Path(args.data_dir) / "category_taxonomy.txt", encoding="utf-8") if l.strip()]
    cls_of = {p: j for j, p in enumerate(paths)}
    n_cls = len(paths)
    item_ids = [it["item_id"] for it in catalog]
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    y_tr = np.array([cls_of[q["category_path"]] for q in train])
    y_va = np.array([cls_of[q["category_path"]] for q in val])
    gold_va = np.array([pos_of[q["item_id"]] for q in val])
    print(f"{n_cls} leaf categories, {len(set(y_tr))} seen in the train split", flush=True)

    # ---- query classifier (reviews -> category)
    vec_q = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2),
                            max_features=args.max_features, dtype=np.float32)
    xq_tr = vec_q.fit_transform([query_text(q) for q in train])
    xq_va = vec_q.transform([query_text(q) for q in val])
    pq_va = fit_proba(xq_tr, y_tr, xq_va, n_cls, "query classifier")

    # ---- item classifier (metadata -> category), trained on train-split gold items only
    vec_i = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2),
                            max_features=args.max_features, dtype=np.float32)
    xi_all = vec_i.fit_transform([item_text(it) for it in catalog])
    tr_pos = np.array([pos_of[q["item_id"]] for q in train])
    pi = fit_proba(xi_all[tr_pos], y_tr, xi_all, n_cls, "item classifier")
    pred_item_acc = float((pi[gold_va].argmax(1) == y_va).mean())  # val items were never seen
    pi[tr_pos] = 0
    pi[tr_pos, y_tr] = 1  # known category for the train-split items

    res = {"query_cls_acc@1": float((pq_va.argmax(1) == y_va).mean()),
           "query_cls_acc@5": float((np.argsort(-pq_va, 1)[:, :5] == y_va[:, None]).any(1).mean()),
           "item_cls_acc@1 (val gold items)": pred_item_acc}
    print(json.dumps(res, indent=1), flush=True)

    # ---- category agreement at each level of the path
    levels = {"leaf": np.eye(n_cls, dtype=np.float32)}
    for d in (1, 2, 3):
        levels[f"L{d}"] = level_matrix(paths, d)

    hyb = np.load(Path(args.out_dir) / "cands" / f"{args.hybrid}_val.npz")
    assert hyb["qids"].tolist() == [q["query_id"] for q in val]
    a = float(hyb["alpha"])
    h_idx = hyb["idx"]
    h_s = a * hyb["bm25"].astype(np.float32) + (1 - a) * hyb["dense"].astype(np.float32)
    ce = np.load(Path(args.out_dir) / "cands" / f"{args.rerank}_val_scores.npz")
    c_idx, c_base = ce["idx"], zscore(ce["ce"]) + args.w_hyb * zscore(ce["hyb"])

    def cat_score(idx, m, q=None):
        q = pq_va @ m if q is None else q   # (n_val, n_coarse)
        it = (pi @ m)[idx]                  # (n_val, k, n_coarse)
        return np.log(np.einsum("qc,qkc->qk", q, it) + 1e-6)

    def oracle_score(idx, m):
        # upper bound: the query's true category instead of the predicted one
        return cat_score(idx, m, m[y_va])

    halves = np.arange(len(val)) % 2 == 0
    out = {"classifiers": res, "hybrid": {}, "final": {}}
    print(f"\nbaseline  hybrid R@10={recall(h_idx, gold_va, 10):.4f} R@30={recall(h_idx, gold_va, 30):.4f} "
          f"R@50={recall(h_idx, gold_va, 50):.4f} | final R@10={recall(rank(c_idx, c_base), gold_va, 10):.4f}")

    def cross_fit(idx, base, cat):
        # pick w on one half, score on the other half -> held-out R@10
        cat = zscore(cat) if args.cat_norm == "z" else cat  # raw = log-prob as is (no blow-up when all agree)
        grid = {w: rank(idx, base + w * cat) for w in args.weights}
        r10 = {w: (grid[w][:, :10] == gold_va[:, None]).any(1) for w in args.weights}
        held = []
        for tune in (halves, ~halves):
            w = max(args.weights, key=lambda w: r10[w][tune].mean())
            held.append(r10[w][~tune])
        return float(np.concatenate(held).mean()), {w: float(r10[w].mean()) for w in args.weights}, grid

    for name, m in levels.items():
        for kind, fn in (("pred", cat_score), ("oracle", oracle_score)):
            ch = fn(h_idx, m)
            held, by_w, grid = cross_fit(h_idx, h_s, ch)
            best_w = max(by_w, key=by_w.get)
            top = grid[best_w]
            out["hybrid"][f"{name}/{kind}"] = {"held_out_R@10": held, "R@10_by_w": by_w, "best_w": best_w,
                                               "R@30@best_w": recall(top, gold_va, 30),
                                               "R@50@best_w": recall(top, gold_va, 50)}
            cc = fn(c_idx, m)
            held_c, by_w_c, _ = cross_fit(c_idx, c_base, cc)
            out["final"][f"{name}/{kind}"] = {"held_out_R@10": held_c, "R@10_by_w": by_w_c}
            print(f"{name:>4}/{kind:<6} hybrid: held-out R@10={held:.4f} (best w={best_w}: "
                  f"R@10={by_w[best_w]:.4f} R@30={recall(top, gold_va, 30):.4f} R@50={recall(top, gold_va, 50):.4f}) | "
                  f"final: held-out R@10={held_c:.4f} (best {max(by_w_c.values()):.4f})", flush=True)

    out["baseline"] = {"hybrid_R@10": recall(h_idx, gold_va, 10), "hybrid_R@30": recall(h_idx, gold_va, 30),
                       "hybrid_R@50": recall(h_idx, gold_va, 50),
                       "final_R@10": recall(rank(c_idx, c_base), gold_va, 10)}

    # ---- why: how often are the wrong items already in the gold item's category?
    # item category = true one for train-split items, predicted (argmax) for the rest
    item_cat = pi.argmax(1)
    top = rank(c_idx, c_base)[:, :10]
    hit = (top == gold_va[:, None]).any(1)
    same = item_cat[top] == y_va[:, None]                       # (n_val, 10)
    wrong = top != gold_va[:, None]
    top1_wrong = top[:, 0] != gold_va
    out["error_analysis"] = {
        "share_of_wrong_top10_items_in_gold_leaf": float(same[wrong].mean()),
        "misses: share_of_top10_in_gold_leaf": float(same[~hit].mean()),
        "wrong_top1_in_gold_leaf": float(same[top1_wrong, 0].mean()),
        "wrong_top1_in_gold_L1": float((level_matrix(paths, 1).argmax(1)[item_cat[top[top1_wrong, 0]]]
                                        == level_matrix(paths, 1).argmax(1)[y_va[top1_wrong]]).mean()),
    }
    print("\nerror analysis (final top-10 on val):", json.dumps(out["error_analysis"], indent=1), flush=True)
    path = Path(args.out_dir) / f"category_signal_{args.cat_norm}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--hybrid", default="hybrid_bert", help="outputs/cands/<name>_val.npz (top-100)")
    p.add_argument("--rerank", default="rerank_bert", help="outputs/cands/<name>_val_scores.npz (top-30)")
    p.add_argument("--w_hyb", type=float, default=2.0, help="w of the saved final score z(ce) + w z(hyb)")
    p.add_argument("--weights", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5])
    p.add_argument("--cat_norm", choices=["z", "raw"], default="z",
                   help="z: per-query z-score of cat (like the other scores); raw: log-probability as is")
    p.add_argument("--reg", type=float, default=1e-5, help="SGD alpha (L2 strength)")
    p.add_argument("--max_features", type=int, default=100000)
    args = p.parse_args()
    main()
