"""Fine-tune a bi-encoder (default bert-base-uncased) on the train (reviews, item) pairs.

Three ranking losses share the same batches so they can be compared directly:
  pointwise : each (query, item) score is a binary classification (BCE)
  pairwise  : gold item must beat every negative by a margin (hinge)
  listwise  : softmax over gold + all negatives, pick the gold one (InfoNCE)
Negatives = other gold items in the batch + `n_neg` hard negatives: top ranked wrong items
of BM25 (--neg_source bm25, default) or of the untrained model itself (--neg_source model).
Plain BERT cannot search before training, so its own top items are close to random.
"""
import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from bm25 import BM25
from utils import (SEED, item_text, load_data, load_pseudo, query_text, recall_at_k, save_predictions,
                   set_seed, topk_from_scores, train_val_split, write_submission)


class Encoder(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name)

    def forward(self, batch):
        h = self.bert(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # mean pooling, same as e5
        return F.normalize(emb, dim=-1)


class Retriever:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.model = Encoder(args.model).to(device)
        e5 = "e5" in args.model
        self.qp, self.pp = ("query: ", "passage: ") if e5 else ("", "")

    def amp(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def tokenize(self, texts, max_len):
        b = self.tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in b.items()}

    # ---- texts
    def item_texts(self, items):
        return [self.pp + item_text(it) for it in items]

    def query_texts(self, queries):
        if self.args.query_mode == "concat":
            return [self.qp + " ".join(r["text"] for r in q["reviews"]) for q in queries], self.args.q_max_len
        return [self.qp + r["text"] for q in queries for r in q["reviews"]], self.args.r_max_len

    def pool_queries(self, emb, n_query):
        if self.args.query_mode == "concat":
            return emb
        return F.normalize(emb.view(n_query, 5, -1).mean(1), dim=-1)

    # ---- training-time embeddings (with grad)
    def embed_queries(self, queries):
        texts, max_len = self.query_texts(queries)
        return self.pool_queries(self.model(self.tokenize(texts, max_len)), len(queries))

    def embed_items(self, items):
        return self.model(self.tokenize(self.item_texts(items), self.args.p_max_len))

    # ---- inference
    @torch.no_grad()
    def encode(self, texts, max_len, bs):
        self.model.eval()
        order = np.argsort([len(t) for t in texts])  # similar lengths together -> less padding
        out = []
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            with self.amp():
                out.append(self.model(self.tokenize([texts[i] for i in idx], max_len)).float().cpu())
        emb = torch.cat(out)
        res = torch.empty_like(emb)
        res[torch.from_numpy(order)] = emb
        return res

    def encode_items(self, items):
        return self.encode(self.item_texts(items), self.args.p_max_len, self.args.eval_bs).numpy()

    def encode_queries(self, queries):
        texts, max_len = self.query_texts(queries)
        return self.pool_queries(self.encode(texts, max_len, self.args.eval_bs), len(queries)).numpy()


def search(q_emb, item_emb, k, batch=2048):
    return np.vstack([topk_from_scores(q_emb[s:s + batch] @ item_emb.T, k)
                      for s in range(0, len(q_emb), batch)])


def bm25_top(train, catalog, k, batch=1000):
    # same BM25 setting as the tuned baseline (k1=3, b=1, log query weights)
    bm = BM25(3.0, 1.0).fit([item_text(it) for it in catalog])
    qm = bm.query_matrix([query_text(q) for q in train], "log")
    return np.vstack([topk_from_scores((qm[s:s + batch] @ bm.W).toarray(), k)
                      for s in range(0, len(train), batch)])


def mine_hard_negatives(ret, train, catalog, gold_idx, pool, cache, source):
    if cache and cache.exists():
        print(f"hard negatives from {cache}")
        return np.load(cache)
    t0 = time.time()
    if source == "bm25":
        top = bm25_top(train, catalog, pool + 1)
    else:
        top = search(ret.encode_queries(train), ret.encode_items(catalog), pool + 1)
    negs = np.array([[c for c in row if c != g][:pool] for row, g in zip(top, gold_idx)])
    hit = float((top == gold_idx[:, None]).any(axis=1).mean())
    print(f"mined hard negatives with {source} ({time.time() - t0:.0f}s), gold in top-{pool + 1}: {hit:.3f}")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, negs)
    return negs


def ranking_loss(scores, pos_col, valid, args, bias):
    """scores: (B, D) cosine sims, pos_col: (B,) gold column, valid: (B, D) usable negatives."""
    B = scores.size(0)
    rows = torch.arange(B, device=scores.device)
    pos = scores[rows, pos_col]

    if args.loss == "listwise":
        logits = (scores / args.tau).masked_fill(~valid, float("-inf"))
        logits[rows, pos_col] = pos / args.tau
        return F.cross_entropy(logits, pos_col)

    if args.loss == "pairwise":
        hinge = F.relu(args.margin - pos[:, None] + scores)
        return hinge[valid].mean()

    # pointwise: 1 gold vs many negatives, so average the two sides separately
    logits = scores / args.tau + bias
    pos_loss = F.binary_cross_entropy_with_logits(logits[rows, pos_col], torch.ones_like(pos))
    neg_loss = F.binary_cross_entropy_with_logits(logits[valid], torch.zeros_like(logits[valid]))
    return (pos_loss + neg_loss) / 2


def evaluate(ret, val, catalog, item_ids):
    item_emb = ret.encode_items(catalog)
    pred = item_ids[search(ret.encode_queries(val), item_emb, 10)]
    golds = [q["item_id"] for q in val]
    return item_emb, pred, recall_at_k(pred.tolist(), golds, 1), recall_at_k(pred.tolist(), golds)


def main(args):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    if args.limit:
        # tiny run to check the code on CPU
        train, val, test = train[:args.limit], val[:args.limit // 2], test[:args.limit // 2]
        keep = {q["item_id"] for q in train + val}
        catalog = [it for it in catalog if it["item_id"] in keep] + \
                  [it for it in catalog if it["item_id"] not in keep][:args.limit * 3]
    if args.pseudo:
        # self-training: val/test queries with a confident predicted item join the train pairs
        extra = load_pseudo(args.pseudo, val, test)
        print(f"pseudo labels: +{len(extra):,} queries from {args.pseudo}")
        train = train + extra

    item_ids = np.array([it["item_id"] for it in catalog])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    gold_idx = np.array([pos_of[q["item_id"]] for q in train])

    ret = Retriever(args, device)
    print(f"model={args.model} loss={args.loss} device={device} train={len(train):,} val={len(val):,}")

    negs = None
    if args.n_neg > 0:
        tag = "bm25_k3_b1" if args.neg_source == "bm25" else f"{args.model.replace('/', '_')}_{args.query_mode}"
        cache = None if (args.limit or args.pseudo) else out / "cache" / f"hardneg_{tag}_pool{args.neg_pool}.npy"
        negs = mine_hard_negatives(ret, train, catalog, gold_idx, args.neg_pool, cache, args.neg_source)

    bias = torch.nn.Parameter(torch.zeros((), device=device))  # only used by pointwise
    params = list(ret.model.parameters())
    groups = [{"params": params, "lr": args.lr, "weight_decay": 0.01}]
    if args.loss == "pointwise":
        groups.append({"params": [bias], "lr": 1e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    steps = math.ceil(len(train) / args.bs) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
    rng = np.random.default_rng(SEED)

    # early stopping: keep the epoch with the best val (R@10, then R@1); stop after `patience`
    # epochs without improvement. The best weights are what gets saved and used for test.
    if args.patience:
        args.eval_every_epoch = True
    log, best, best_ep, best_state, bad = [], (-1.0, -1.0), 0, None, 0
    ckpt = out / "ckpt" / args.name
    for ep in range(args.epochs):
        ret.model.train()
        perm = rng.permutation(len(train))
        t0, run_loss = time.time(), 0.0
        for step, s in enumerate(range(0, len(perm), args.bs)):
            bi = perm[s:s + args.bs]
            doc_idx = list(gold_idx[bi])
            if negs is not None:
                for i in bi:
                    doc_idx += list(rng.choice(negs[i], args.n_neg, replace=False))
            doc_idx = torch.tensor(doc_idx, device=device)
            gold = torch.tensor(gold_idx[bi], device=device)
            pos_col = torch.arange(len(bi), device=device)

            # a column is a valid negative unless it is (a copy of) this query's gold item
            valid = doc_idx[None, :] != gold[:, None]

            with ret.amp():
                q = ret.embed_queries([train[i] for i in bi])
                d = ret.embed_items([catalog[i] for i in doc_idx.tolist()])
                scores = (q @ d.T).float()
                if args.loss == "pointwise" and ep == 0 and step == 0:
                    # cosine sims of e5 / BERT sit high (0.7-0.9) for everything, so without a shift
                    # every pair starts as a confident "positive"
                    with torch.no_grad():
                        bias.fill_(-scores.mean().item() / args.tau)
                loss = ranking_loss(scores, pos_col, valid, args, bias)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            run_loss += loss.item()
            if (step + 1) % args.log_every == 0:
                print(f"ep {ep + 1} step {step + 1}/{math.ceil(len(perm) / args.bs)} "
                      f"loss {run_loss / args.log_every:.4f} ({time.time() - t0:.0f}s)")
                run_loss = 0.0

        if not (args.eval_every_epoch or ep == args.epochs - 1):
            # not evaluated this epoch: still save so a stopped notebook doesn't lose everything
            ret.model.bert.save_pretrained(ckpt)
            ret.tok.save_pretrained(ckpt)
            continue
        e_item_emb, e_val_pred, r1, r10 = evaluate(ret, val, catalog, item_ids)
        log.append({"epoch": ep + 1, "R@1": r1, "R@10": r10})
        improved = (r10, r1) > best
        print(f"[val] ep {ep + 1} {args.name}  R@1={r1:.4f}  R@10={r10:.4f}" + ("  (best so far)" if improved else ""))
        if improved:
            best, best_ep, bad = (r10, r1), ep + 1, 0
            item_emb, val_pred = e_item_emb, e_val_pred
            best_state = {k: v.detach().cpu().clone() for k, v in ret.model.state_dict().items()}
            ret.model.bert.save_pretrained(ckpt)  # the checkpoint folder always holds the best epoch
            ret.tok.save_pretrained(ckpt)
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"early stop after epoch {ep + 1}: no val improvement for {bad} epochs")
                break

    print(f"[val] best epoch {best_ep} {args.name}  R@1={best[1]:.4f}  R@10={best[0]:.4f}")
    ret.model.load_state_dict(best_state)  # test uses the best epoch, not the last one
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}.json").write_text(json.dumps(
        {"args": vars(args), "val": log, "best_epoch": best_ep, "stopped_epoch": log[-1]["epoch"]}, indent=2))
    save_predictions(out / f"{args.name}_val_top10.json", [q["query_id"] for q in val], val_pred.tolist())
    if args.skip_test:
        return

    test_pred = item_ids[search(ret.encode_queries(test), item_emb, 10)]
    qids = [q["query_id"] for q in test]
    save_predictions(out / f"{args.name}_test_top10.json", qids, test_pred.tolist())
    if not args.limit:
        write_submission(out / "submissions" / f"{args.student_id}_{args.name}.csv", qids, test_pred.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default=None)
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--loss", choices=["pointwise", "pairwise", "listwise"], default="listwise")
    p.add_argument("--query_mode", choices=["mean", "concat"], default="concat")
    p.add_argument("--q_max_len", type=int, default=384, help="concat mode: 5 reviews in one text")
    p.add_argument("--r_max_len", type=int, default=128, help="mean mode: per review")
    p.add_argument("--p_max_len", type=int, default=256, help="item text")
    p.add_argument("--n_neg", type=int, default=3, help="hard negatives per query (0 = in-batch only)")
    p.add_argument("--neg_source", choices=["bm25", "model"], default="bm25",
                   help="where hard negatives come from")
    p.add_argument("--neg_pool", type=int, default=30, help="sample hard negatives from this many top wrong items")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every_epoch", action="store_true")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: stop after this many epochs without val improvement (0 = off); "
                        "turns on --eval_every_epoch, the best epoch is kept")
    p.add_argument("--pseudo", default=None, help="JSON of pseudo-labelled val/test queries (self_train.py)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip_test", action="store_true")
    a = p.parse_args()
    a.name = a.name or f"ft_{a.loss}_neg{a.n_neg}"
    main(a)
