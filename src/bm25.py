import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from utils import (item_text, load_data, query_text, recall_at_k, save_predictions,
                   set_seed, topk_from_scores, train_val_split, write_submission)


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(lowercase=True, stop_words="english",
                                   token_pattern=r"(?u)\b[a-z0-9][a-z0-9]+\b", dtype=np.float32)

    def fit(self, docs):
        tf = self.vec.fit_transform(docs).tocsr()
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        # bm25 term weight, computed once per (doc, term) pair
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf.data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        tf.data *= self.idf[tf.indices]
        self.W = tf.T.tocsr()  # (vocab, n_docs)
        return self

    def query_matrix(self, queries, mode="binary"):
        q = self.vec.transform(queries).tocsr()
        if mode == "binary":
            q.data[:] = 1
        elif mode == "log":
            q.data = np.log1p(q.data)
        return q

    def search(self, queries, k=10, mode="binary", batch=1000):
        q = self.query_matrix(queries, mode)
        out = []
        for s in range(0, q.shape[0], batch):
            scores = (q[s:s + batch] @ self.W).toarray()
            out.append(topk_from_scores(scores, k))
        return np.vstack(out)


def main(args):
    set_seed()
    catalog, train, test = load_data(args.data_dir)
    _, val = train_val_split(train)
    item_ids = np.array([it["item_id"] for it in catalog])

    def doc(it):
        # repeat the title so it counts more than long feature/description text
        return " ".join([it["title"]] * args.title_rep) + " " + item_text(it, args.fields)

    t0 = time.time()
    bm25 = BM25(args.k1, args.b).fit([doc(it) for it in catalog])
    print(f"index built: vocab={len(bm25.idf):,} ({time.time() - t0:.0f}s)")

    val_top = bm25.search([query_text(q) for q in val], mode=args.query_mode)
    val_pred = item_ids[val_top]
    r10 = recall_at_k(val_pred.tolist(), [q["item_id"] for q in val])
    r1 = recall_at_k(val_pred.tolist(), [q["item_id"] for q in val], k=1)
    print(f"[val] k1={args.k1} b={args.b} title_rep={args.title_rep} fields={args.fields} "
          f"query={args.query_mode}  R@1={r1:.4f}  R@10={r10:.4f}")

    out = Path(args.out_dir)
    save_predictions(out / f"{args.name}_val_top10.json", [q["query_id"] for q in val], val_pred.tolist())
    if args.skip_test:
        return

    t0 = time.time()
    test_pred = item_ids[bm25.search([query_text(q) for q in test], mode=args.query_mode)]
    print(f"test done ({time.time() - t0:.0f}s)")
    qids = [q["query_id"] for q in test]
    save_predictions(out / f"{args.name}_test_top10.json", qids, test_pred.tolist())
    write_submission(out / "submissions" / f"{args.student_id}_{args.name}.csv", qids, test_pred.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default="bm25")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--k1", type=float, default=1.2)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--title_rep", type=int, default=1)
    p.add_argument("--fields", nargs="+", default=["store", "features", "description"])
    p.add_argument("--query_mode", choices=["binary", "log", "tf"], default="binary")
    p.add_argument("--skip_test", action="store_true")
    main(p.parse_args())
