import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from utils import (item_text, load_data, recall_at_k, save_predictions, set_seed,
                   topk_from_scores, train_val_split, write_submission)

# e5 expects these prefixes (e5 model cards). Note: e5-base-v2 is not allowed in this
# project (TA, 2026-11-13: training data not documented); bert-base-uncased is the default.
# set to "" in main() for models that weren't trained with them (e.g. plain BERT)
Q_PREFIX, P_PREFIX = "query: ", "passage: "


def encode(model, texts, bs):
    return model.encode(texts, batch_size=bs, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True).astype(np.float32)


def embed_queries(model, queries, mode, bs):
    if mode == "concat":
        texts = [Q_PREFIX + " ".join(r["text"] for r in q["reviews"]) for q in queries]
        return encode(model, texts, bs)
    # mean: embed each review on its own, then average the 5 vectors
    texts = [Q_PREFIX + r["text"] for q in queries for r in q["reviews"]]
    emb = encode(model, texts, bs).reshape(len(queries), 5, -1).mean(axis=1)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def search(q_emb, item_emb, k=10, batch=2048):
    out = []
    for s in range(0, len(q_emb), batch):
        out.append(topk_from_scores(q_emb[s:s + batch] @ item_emb.T, k))
    return np.vstack(out)


def main(args):
    global Q_PREFIX, P_PREFIX
    if "e5" not in args.model:
        Q_PREFIX = P_PREFIX = ""
    set_seed()
    catalog, train, test = load_data(args.data_dir)
    _, val = train_val_split(train)
    if args.limit:
        # quick smoke test: only keep the gold items of a few val queries + some random items
        val = val[:args.limit]
        keep = {q["item_id"] for q in val}
        catalog = [it for it in catalog if it["item_id"] in keep] + \
                  [it for it in catalog if it["item_id"] not in keep][:args.limit * 5]
        test = test[:args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = args.max_len
    if device == "cuda":
        model.half()
    print(f"model={args.model} device={device} items={len(catalog):,}")

    out = Path(args.out_dir)
    item_ids = np.array([it["item_id"] for it in catalog])
    cache = out / "cache" / f"{args.model.replace('/', '_')}_{args.max_len}_items.npy"
    if cache.exists() and not args.limit:
        item_emb = np.load(cache)
    else:
        t0 = time.time()
        item_emb = encode(model, [P_PREFIX + item_text(it) for it in catalog], args.bs)
        print(f"items encoded ({time.time() - t0:.0f}s)")
        if not args.limit:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, item_emb)

    val_pred = item_ids[search(embed_queries(model, val, args.query_mode, args.bs), item_emb)]
    golds = [q["item_id"] for q in val]
    print(f"[val] {args.model} query={args.query_mode} max_len={args.max_len}  "
          f"R@1={recall_at_k(val_pred.tolist(), golds, 1):.4f}  "
          f"R@10={recall_at_k(val_pred.tolist(), golds):.4f}")
    save_predictions(out / f"{args.name}_val_top10.json", [q["query_id"] for q in val], val_pred.tolist())
    if args.skip_test:
        return

    test_pred = item_ids[search(embed_queries(model, test, args.query_mode, args.bs), item_emb)]
    qids = [q["query_id"] for q in test]
    save_predictions(out / f"{args.name}_test_top10.json", qids, test_pred.tolist())
    if not args.limit:
        write_submission(out / "submissions" / f"{args.student_id}_{args.name}.csv", qids, test_pred.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default="dense_bert")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--query_mode", choices=["mean", "concat"], default="mean")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="small run for checking the code on CPU")
    p.add_argument("--skip_test", action="store_true")
    main(p.parse_args())
