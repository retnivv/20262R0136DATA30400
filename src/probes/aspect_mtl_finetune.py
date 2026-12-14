"""Aspect-enhanced bi-encoder by multi-task learning (lecture "Search 3": MTBERT of Multi-Aspect Dense Retrieval,
KDD'22; index learning of TaxoIndex, EMNLP'24), pilot on the laptop GPU.

The bi-encoder pilot bi_chunks_c510 (src/probes/biencoder_local.sh: bert-base-uncased, first 4,000 train queries,
3 epochs, batch 32, listwise loss with in-batch + 3 BM25 hard negatives, review chunks <= 510 tokens) with one
change: two classification heads on the pooled vector, trained together with the ranking loss.
  topic head   the nodes of category_taxonomy.txt (every prefix of a path, so all 4 levels). Label of a train
               query = the 4 nodes on the path of its item (train_gold.json); the same label for its gold item.
               Only the items of the 4,000 training queries have a label here, as in the baseline's budget.
  phrase head  "indicative phrases" of an item = its --k_phr highest TF-IDF 1-2 grams of title + store + features
               (no label needed, all 50,000 items). Label of a query = the phrases of its gold item ("labels of
               the relevant documents", TaxoIndex); label of an item = its own phrases.
Both heads: cross-entropy of softmax(logits) against the label set with equal weights, as TaxoIndex's L_IL.
  loss = L_rank + lam_t (L_topic(Q) + L_topic(D)) + lam_p (L_phrase(Q) + L_phrase(D))
Nothing changes at inference for the dense score (the aspects are meant to be absorbed by the vectors, MTBERT).
On top, the phrase head gives a second score, the way TaxoIndex uses its predictions at test time:
  aspect(q, i) = mean over the phrases v of item i of log p(v | q)        (items without phrases: the row minimum)
reported alone and added to the hybrid: a z(bm25) + (1 - a) z(dense) + b z(aspect).

Baseline numbers (bi_chunks_c510, outputs/bi/summary.txt): dense R@10 0.4255, R@100 0.8140; hybrid a=0.3 R@10 0.6145,
R@100 0.9160. With --lam_t 0 --lam_p 0 this script is that run (same seed, batches and negatives).

Run from the repo root: python src/probes/aspect_mtl_finetune.py --name mtl_both01 --lam_t 0.1 --lam_p 0.1
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, "src")
from bm25 import BM25
from finetune import Retriever, mine_hard_negatives, ranking_loss, zscore
from utils import SEED, item_text, load_data, query_text, set_seed, smoke_subset, train_val_split

KS = (1, 10, 30, 50, 100)
SCALE = 16.0   # the pooled vectors have unit length; the heads read them times this


def build_aspects(catalog, tax_file, k_phr, vocab):
    """topic nodes (every prefix of a taxonomy path) and the phrase sets of the items"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    paths = [l.strip() for l in open(tax_file, encoding="utf-8") if l.strip()]
    nodes = {}
    for p in paths:
        parts = p.split(" > ")
        for d in range(1, len(parts) + 1):
            nodes.setdefault(" > ".join(parts[:d]), len(nodes))
    leaves = np.array(sorted({nodes[p] for p in paths}))

    def path_nodes(path):
        parts = path.split(" > ")
        return [nodes[" > ".join(parts[:d])] for d in range(1, len(parts) + 1) if " > ".join(parts[:d]) in nodes]

    txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in catalog]
    vec = TfidfVectorizer(min_df=5, max_df=0.05, ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                          max_features=vocab)
    X = vec.fit_transform(txt).tocsr()
    rows, cols = [], []
    for i in range(X.shape[0]):
        a, b = X.indptr[i], X.indptr[i + 1]
        if b > a:
            o = np.argsort(-X.data[a:b], kind="stable")[:k_phr]
            cols.append(X.indices[a:b][o]); rows.append(np.full(len(o), i))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    P = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=X.shape)
    P = sp.diags(1.0 / np.maximum(P.sum(1).A1, 1.0)).dot(P).tocsr().astype(np.float32)   # rows sum to 1 (or 0)
    return nodes, leaves, path_nodes, P, np.array(vec.get_feature_names_out())


class Heads(torch.nn.Module):
    def __init__(self, dim, n_topic, n_phrase):
        super().__init__()
        self.topic = torch.nn.Linear(dim, n_topic)
        self.phrase = torch.nn.Linear(dim, n_phrase)

    def forward(self, emb, which):
        return getattr(self, which)(SCALE * emb.float())


def soft_ce(logits, target):
    """cross-entropy against label sets: target rows sum to 1; rows without a label are skipped"""
    has = target.sum(1) > 0
    if not bool(has.any()):
        return logits.sum() * 0.0
    return -(target[has] * F.log_softmax(logits[has], dim=-1)).sum(1).mean()


def topic_target(paths, path_nodes, n_topic, device):
    t = torch.zeros(len(paths), n_topic, device=device)
    for r, p in enumerate(paths):
        ids = path_nodes(p) if p else []
        if ids:
            t[r, ids] = 1.0 / len(ids)
    return t


def recalls(rank):
    return {f"R@{k}": float((rank < k).mean()) for k in KS}


@torch.no_grad()
def final_eval(ret, heads, val, catalog, pos_of, A, args):
    nodes, leaves, path_nodes, P, vocab = A
    device, name = ret.device, args.name
    gold = np.array([pos_of[q["item_id"]] for q in val]); nq = len(val)
    item_emb = ret.encode_items(catalog)
    u, owner = ret.encode_queries(val)
    res = {}

    # what the heads predict for a val query (logits averaged over its chunks)
    LP = None
    if heads is not None:
        heads.eval()
        ut = torch.as_tensor(u, device=device); own = torch.as_tensor(owner, device=device)
        cnt = torch.bincount(own, minlength=nq).float()[:, None]

        def per_query(which):
            lg = torch.cat([heads(ut[s:s + 2048], which) for s in range(0, len(ut), 2048)])
            return torch.zeros(nq, lg.size(1), device=device).index_add_(0, own, lg) / cnt

        if args.lam_t > 0:
            lt = per_query("topic")[:, torch.as_tensor(leaves, device=device)].cpu().numpy()
            gl = np.array([np.searchsorted(leaves, path_nodes(q["category_path"])[-1]) for q in val])
            rk = (lt > lt[np.arange(nq), gl][:, None]).sum(1)
            res["leaf_acc"] = {"acc@1": float((rk < 1).mean()), "acc@5": float((rk < 5).mean())}
            print(f"[aspect] {name} leaf category from the reviews: acc@1 {res['leaf_acc']['acc@1']:.4f}  "
                  f"acc@5 {res['leaf_acc']['acc@5']:.4f}  ({len(leaves)} leaves)", flush=True)
        if args.lam_p > 0:
            LP = F.log_softmax(per_query("phrase"), dim=-1).cpu().numpy()
            G = P[gold]; n_g = np.diff(G.indptr); out = {}
            order = np.argsort(-LP, 1)[:, :100]
            for k in (20, 100):
                hit = np.array([np.isin(G.indices[G.indptr[r]:G.indptr[r + 1]], order[r, :k]).sum() for r in range(nq)])
                out[f"recall@{k}"] = float((hit[n_g > 0] / n_g[n_g > 0]).mean())
            res["phrase"] = out
            print(f"[aspect] {name} phrases of the gold item among the predicted top-20 / top-100: "
                  f"{out['recall@20']:.4f} / {out['recall@100']:.4f}  (vocabulary {P.shape[1]:,}, "
                  f"{n_g.mean():.1f} phrases per gold item)", flush=True)
            for r in range(3):
                print(f"  e.g. {catalog[gold[r]]['title'][:70]!r} -> {', '.join(vocab[order[r, :10]])}", flush=True)

    bm = BM25(3.0, 1.0).fit([item_text(it) for it in catalog])
    qb = bm.query_matrix([query_text(q) for q in val], "log")
    has_phr = np.diff(P.indptr) > 0
    alphas, betas = (0.2, 0.3, 0.4), ((0.0, 0.1, 0.25, 0.5, 1.0) if LP is not None else (0.0,))
    ranks = {}

    def add(key, S, rows):
        ranks.setdefault(key, []).append((S > S[np.arange(len(rows)), gold[rows]][:, None]).sum(1))

    s = 0
    for d in ret.full_scores((u, owner), item_emb):
        rows = np.arange(s, s + len(d)); s += len(d)
        zb, zd = zscore((qb[rows] @ bm.W).toarray()), zscore(d)
        add("dense only", zd, rows)
        za = None
        if LP is not None:
            asp = np.asarray((P @ LP[rows].T).T)                    # mean log p of the phrases of every item
            asp[:, ~has_phr] = asp[:, has_phr].min(1, keepdims=True)
            add("aspect only", asp, rows)
            za = zscore(asp)
            for b in betas[1:]:
                add(f"dense + {b} aspect", zd + b * za, rows)
        for a in alphas:
            for b in betas:
                add(f"hybrid a={a}" + (f" + {b} aspect" if b else ""), a * zb + (1 - a) * zd + (b * za if b else 0), rows)
    for key, r in ranks.items():
        res[key] = recalls(np.concatenate(r))
        print(f"[val-recall] {name} {key}  " + "  ".join(f"{k}={v:.4f}" for k, v in res[key].items()), flush=True)
    return res


def main(args):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    if args.smoke:   # tiny run to check the code
        catalog, train, val, test = smoke_subset(catalog, train, val, test, args.smoke)
    train = train[:args.train_limit]
    item_ids = np.array([it["item_id"] for it in catalog])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    gold_idx = np.array([pos_of[q["item_id"]] for q in train])

    ret = Retriever(args, device)
    ret.model.bert.gradient_checkpointing_enable()
    print(f"model={args.model} device={device} train={len(train):,} val={len(val):,} "
          f"lam_t={args.lam_t} lam_p={args.lam_p}", flush=True)
    cache = None if args.smoke else out / "cache" / f"hardneg_bm25_k3_b1_pool{args.neg_pool}_n{args.train_limit}.npy"
    negs = mine_hard_negatives(ret, train, catalog, gold_idx, args.neg_pool, cache, "bm25")

    use = args.lam_t > 0 or args.lam_p > 0
    A = build_aspects(catalog, Path(args.data_dir) / "category_taxonomy.txt", args.k_phr, args.vocab)
    nodes, leaves, path_nodes, P, vocab = A
    print(f"aspects: {len(nodes)} topic nodes ({len(leaves)} leaves), {P.shape[1]:,} phrases, "
          f"{np.diff(P.indptr).mean():.1f} per item, {int((np.diff(P.indptr) == 0).sum())} items without one", flush=True)
    heads = Heads(ret.model.bert.config.hidden_size, len(nodes), P.shape[1]).to(device) if use else None

    params = list(ret.model.parameters())
    groups = [{"params": params, "lr": args.lr, "weight_decay": 0.01}]
    if use:
        groups.append({"params": list(heads.parameters()), "lr": args.head_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    per_ep = math.ceil(len(train) / args.bs)
    steps = per_ep * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
    rng = np.random.default_rng(SEED)

    def dense(M, idx):
        return torch.as_tensor(M[idx].toarray(), device=device)

    t_all, done = time.time(), 0
    for ep in range(args.epochs):
        ret.model.train()
        if use:
            heads.train()
        perm = rng.permutation(len(train))
        t0, run = time.time(), np.zeros(5)
        for step, s in enumerate(range(0, len(perm), args.bs)):
            bi = perm[s:s + args.bs]
            doc_idx = list(gold_idx[bi])
            for i in bi:
                doc_idx += list(rng.choice(negs[i], args.n_neg, replace=False))
            doc_np = np.array(doc_idx)
            doc_idx = torch.tensor(doc_idx, device=device)
            gold = torch.tensor(gold_idx[bi], device=device)
            pos_col = torch.arange(len(bi), device=device)
            valid = doc_idx[None, :] != gold[:, None]

            with ret.amp():
                q = ret.embed_queries([train[i] for i in bi])
                d = ret.embed_items([catalog[i] for i in doc_np.tolist()])
                loss_r = ranking_loss(ret.scores(q, d).float(), pos_col, valid, args, None)
            parts = [loss_r.item(), 0.0, 0.0, 0.0, 0.0]
            loss = loss_r
            if use:
                u, owner = q                                   # chunk vectors and the query each belongs to
                paths = [train[i]["category_path"] for i in bi]
                if args.lam_t > 0:
                    tq = topic_target([paths[o] for o in owner], path_nodes, len(nodes), device)
                    td = topic_target(paths, path_nodes, len(nodes), device)
                    l_tq = soft_ce(heads(u, "topic"), tq); l_td = soft_ce(heads(d[:len(bi)], "topic"), td)
                    loss = loss + args.lam_t * (l_tq + l_td); parts[1:3] = l_tq.item(), l_td.item()
                if args.lam_p > 0:
                    l_pq = soft_ce(heads(u, "phrase"), dense(P, gold_idx[bi][owner]))
                    l_pd = soft_ce(heads(d, "phrase"), dense(P, doc_np))
                    loss = loss + args.lam_p * (l_pq + l_pd); parts[3:5] = l_pq.item(), l_pd.item()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += parts; done += 1
            if (step + 1) % args.log_every == 0:
                r = run / args.log_every
                print(f"ep {ep + 1} step {step + 1}/{per_ep} loss {r[0]:.4f}  topic q/d {r[1]:.3f}/{r[2]:.3f}  "
                      f"phrase q/d {r[3]:.3f}/{r[4]:.3f} ({time.time() - t0:.0f}s)", flush=True)
                run[:] = 0
            if args.max_steps and done >= args.max_steps:
                break
        if args.max_steps and done >= args.max_steps:
            break
    print(f"training done ({(time.time() - t_all) / 60:.1f} min)", flush=True)
    if args.max_steps and not args.smoke:
        return
    res = final_eval(ret, heads, val, catalog, pos_of, A, args)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}.json").write_text(json.dumps({"args": vars(args), "recall": res}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs/bi")
    p.add_argument("--name", required=True)
    p.add_argument("--lam_t", type=float, default=0.1, help="weight of the topic (taxonomy node) head, 0 = off")
    p.add_argument("--lam_p", type=float, default=0.1, help="weight of the phrase head, 0 = off")
    p.add_argument("--k_phr", type=int, default=15, help="phrases kept per item")
    p.add_argument("--vocab", type=int, default=30000, help="size of the phrase vocabulary")
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--max_steps", type=int, default=0, help="stop training early (code check; no evaluation)")
    p.add_argument("--smoke", type=int, default=0, help="tiny data (N train queries) to check the code end to end")
    # the settings of bi_chunks_c510 (src/probes/biencoder_local.sh); not meant to be changed here
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--train_limit", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--log_every", type=int, default=25)
    a = p.parse_args()
    a.loss, a.query_mode, a.n_neg, a.neg_pool, a.tau, a.margin, a.warmup = "listwise", "chunks", 3, 30, 0.05, 0.1, 0.1
    a.q_max_len, a.r_max_len, a.c_budget, a.p_max_len = 384, 256, 510, 256
    main(a)
