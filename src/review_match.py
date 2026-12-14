"""Train a bi-encoder that tells whether two sets of reviews are about the same item.

Why: about 40% of the test answers are train items, and we hold 5 train reviews of each. The two-case rule
(src/probes/two_case_probe.py) ranks the train candidates with a review-to-review score. BM25 on the words, and
the retrieval bi-encoder (trained on review -> item text pairs), both find only part of the matches
(docs/failure_analysis.md F40). This model is trained for the comparison itself.

Training pairs need no label beyond the grouping of the reviews: the 5 reviews of a train item are shuffled and
split into 2 + 3 (or 3 + 2) at random in every epoch; the two parts are a positive pair, the parts of the other
items in the batch are the negatives (InfoNCE in both directions). Batches are built from items of the same or a
neighbouring category (category_path of train_gold.json), because the score is used among candidates that are
already look-alike products: the model has to tell items of one kind apart, not kinds.

Both sides are encoded the same way as at test time: whole reviews packed into chunks of <= --c_budget tokens,
one vector per chunk (finetune.py Retriever, query side), and a set-to-set score from the chunk-pair cosines:
    for each chunk the soft maximum over the chunks of the other set, tau * log(mean(exp(cos / tau))),
    averaged over the chunks, both directions averaged
(the `lse` score of src/probes/review_dense_probe.py, which reads the saved checkpoint with --units chunks --agg lse).

Only the provided train reviews are used; test reviews are not. Held-out check per epoch: the val-split items,
reviews split 2 + 3 once with a fixed seed, part A must find part B among the 2,000 (R@1 / R@10, both directions).
This is easier than the real task (parts of one review set are more alike than two different samples of reviews
of the same item, F8), so it only shows that training works.

--emb FILE: after training, the chunk vectors of every review set the two-case rule compares (val split, test,
all 20,000 train items) are written to FILE (keys val/test/full + _emb/_own; src/final_fuse.py --dense reads it).
--encode_only: no training, the finished checkpoint outputs/ckpt/<name> is loaded and only FILE is written (the
quick reproduction from a downloaded checkpoint). A finished training leaves outputs/ckpt/<name>/train_done.json.
A stopped training starts over (it is short: 3 epochs of ~14 min on an 8 GB laptop GPU).

  python src/review_match.py --name rm_base --init bert-base-uncased --epochs 3 --emb outputs/cands/rm_base_emb.npz
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from finetune import Retriever
from utils import SEED, load_data, set_seed, train_val_split


def set_scores(ua, oa, ub, ob, tau):
    """(sets of a, sets of b) scores on the cosine scale. ua, ub: unit vectors (chunks); oa, ob: set index of each unit."""
    na, nb = int(oa.max()) + 1, int(ob.max()) + 1
    ex = torch.exp((ua.float() @ ub.float().T) / tau)
    A, B = F.one_hot(oa, na).float(), F.one_hot(ob, nb).float()      # (units of a, sets of a), (units of b, sets of b)
    ca, cb = A.sum(0), B.sum(0)
    best_b = tau * torch.log(ex @ B / cb)                            # (units of a, sets of b): soft max over the units of each b set
    best_a = tau * torch.log(A.T @ ex / ca[:, None])                 # (sets of a, units of b)
    return (A.T @ best_b / ca[:, None] + best_a @ B / cb) / 2


def encode_sets(ret, path, sets):
    """chunk vectors (float32) and the review set each chunk belongs to, for every (name, review sets) in `sets`"""
    t0, E = time.time(), {}
    for name, qs in sets:
        emb, own = ret.encode_queries(qs)
        E[name + "_emb"], E[name + "_own"] = emb.astype(np.float32), np.asarray(own)
        print(f"encoded {name}: {len(emb):,} chunks of {len(qs):,} review sets ({time.time() - t0:.0f}s)", flush=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **E)
    os.replace(tmp, path)  # a stop during the write leaves no half file under the final name
    print(f"review-set vectors -> {path}")


def halves(q, perm, k):
    r = [q["reviews"][i] for i in perm]
    return {"reviews": r[:k]}, {"reviews": r[k:]}


def main(args):
    set_seed()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out = Path(args.out_dir)
    _, full, test = load_data(args.data_dir)
    train, val = train_val_split(full)
    sets = [("val", val), ("test", test), ("full", full)]  # what --emb encodes: always the val split, never cut by --train_all
    if args.train_all:  # final model: every train item (no held-out check left)
        train = full
    if args.limit:
        train, val = train[:args.limit], val[:max(args.limit // 4, 8)]
        sets = [(n, qs[:args.limit]) for n, qs in sets]
    ckpt = out / "ckpt" / args.name
    saved = {}
    if args.encode_only:
        if not args.emb:
            raise SystemExit("--encode_only needs --emb FILE")
        if not (ckpt / "retriever.json").exists():
            raise SystemExit(f"--encode_only: no checkpoint in {ckpt}")
        saved = json.loads((ckpt / "retriever.json").read_text())
        args.init, args.c_budget = str(ckpt), saved.get("c_budget", args.c_budget)
    cfg = SimpleNamespace(model=args.init, query_mode="chunks", q_max_len=384, r_max_len=128, c_budget=args.c_budget,
                          p_max_len=256, tau=args.tau, eval_bs=args.eval_bs)
    ret = Retriever(cfg, device)
    # e5 models: both review sets get "query: " (e5's form for symmetric tasks). Retriever turns the prefixes on when
    # the model name / folder contains "e5"; a checkpoint that recorded its prefix is read by that record instead.
    if "prefix" in saved:
        ret.qp, ret.pp = ("query: ", "passage: ") if saved["prefix"] == "e5" else ("", "")
    prefix = "e5" if ret.qp else "none"
    if args.encode_only:
        print(f"review matcher: checkpoint {ckpt} (text prefixes: {prefix}), encoding only")
        encode_sets(ret, args.emb, sets)
        return
    if args.grad_ckpt:
        ret.model.bert.gradient_checkpointing_enable()
    print(f"review matcher: init={args.init} (text prefixes: {prefix}) device={device} train items={len(train):,} "
          f"held-out items={len(val):,} chunks <= {args.c_budget} tokens, batches by {args.batch_by}")

    # held-out pairs: one fixed 2 + 3 split per val item
    erng = np.random.default_rng(0)
    ev = [halves(q, erng.permutation(len(q["reviews"])), 2) for q in val]

    @torch.no_grad()
    def evaluate(tag):
        ea, oa = ret.encode_queries([a for a, _ in ev])
        eb, ob = ret.encode_queries([b for _, b in ev])
        s = set_scores(torch.as_tensor(ea, device=device), torch.as_tensor(oa, device=device),
                       torch.as_tensor(eb, device=device), torch.as_tensor(ob, device=device), args.agg_tau)
        gold = torch.arange(len(ev), device=device)
        res = {}
        for name, m in (("a->b", s), ("b->a", s.T)):
            top = m.topk(min(10, m.size(1)), dim=1).indices
            res[name] = (float((top[:, 0] == gold).float().mean()), float((top == gold[:, None]).any(1).float().mean()))
        r1, r10 = np.mean([v[0] for v in res.values()]), np.mean([v[1] for v in res.values()])
        print(f"[held-out] {tag} {args.name}  R@1={r1:.4f}  R@10={r10:.4f}  (part A finds part B among {len(ev):,} items)", flush=True)
        return {"R@1": float(r1), "R@10": float(r10)}

    log = [{"epoch": 0, **evaluate("before training")}]
    params = [p for p in ret.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(train) / args.bs) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    rng = np.random.default_rng(SEED)
    cat_key = [str(q.get("category_path", "")) for q in train]
    if not args.no_ckpt and (ckpt / "train_done.json").exists():
        (ckpt / "train_done.json").unlink()  # a new training of this name: the marker comes back when it finishes
    t_start = time.time()
    for ep in range(args.epochs):
        ret.model.train()
        if args.batch_by == "category":
            # items sorted by category path (random order inside a category): a batch holds look-alike items
            tie = rng.random(len(train))
            order = sorted(range(len(train)), key=lambda i: (cat_key[i], tie[i]))
            off = int(rng.integers(0, args.bs))
            order = order[off:] + order[:off]
        else:
            order = list(rng.permutation(len(train)))
        batches = [order[s:s + args.bs] for s in range(0, len(order), args.bs)]
        batches = [batches[i] for i in rng.permutation(len(batches))]
        t0, run_loss = time.time(), 0.0
        for step, bi in enumerate(batches):
            if len(bi) < 2:
                continue
            pairs = [halves(train[i], rng.permutation(len(train[i]["reviews"])), int(rng.choice([2, 3]))) for i in bi]
            with ret.amp():
                ua, oa = ret.embed_queries([a for a, _ in pairs])
                ub, ob = ret.embed_queries([b for _, b in pairs])
            s = set_scores(ua, torch.as_tensor(oa, device=device), ub, torch.as_tensor(ob, device=device), args.agg_tau) / args.tau
            gold = torch.arange(len(bi), device=device)
            loss = (F.cross_entropy(s, gold) + F.cross_entropy(s.T, gold)) / 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % args.log_every == 0:
                print(f"ep {ep + 1} step {step + 1}/{len(batches)} loss {run_loss / args.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
            if args.max_steps and step + 1 >= args.max_steps:
                break
        log.append({"epoch": ep + 1, **evaluate(f"ep {ep + 1}")})
        if not args.no_ckpt:  # saved every epoch: a stopped machine does not lose the run
            ret.model.bert.save_pretrained(ckpt)
            ret.tok.save_pretrained(ckpt)
            (ckpt / "retriever.json").write_text(json.dumps(
                {"query_mode": "chunks", "q_max_len": 384, "r_max_len": 128, "c_budget": args.c_budget, "p_max_len": 256,
                 "tau": args.tau, "prefix": prefix}, indent=2))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}_result.json").write_text(json.dumps(
        {"args": vars(args), "log": log, "train_seconds": round(time.time() - t_start)}, indent=2))
    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    if not args.no_ckpt:
        (ckpt / "train_done.json").write_text(json.dumps({"epochs": args.epochs, "train_items": len(train), "log": log}, indent=2))
    if args.emb:
        encode_sets(ret, args.emb, sets)
    print(f"done {args.name} ({time.time() - t_start:.0f}s)" + ("" if args.no_ckpt else f", checkpoint in {ckpt}"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default="rm_base")
    p.add_argument("--init", default="bert-base-uncased", help="model name or a checkpoint folder to start from")
    p.add_argument("--c_budget", type=int, default=382, help="tokens per chunk of whole reviews")
    p.add_argument("--tau", type=float, default=0.05, help="temperature of the contrastive loss")
    p.add_argument("--agg_tau", type=float, default=0.05, help="temperature of the soft maximum over chunk pairs")
    p.add_argument("--batch_by", choices=["category", "random"], default="category")
    p.add_argument("--train_all", action="store_true", help="train on all 20,000 train items (default: the 18,000 of the train split)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    p.add_argument("--no_ckpt", action="store_true")
    p.add_argument("--emb", default=None, help="npz file for the chunk vectors of the val / test / all train review sets")
    p.add_argument("--encode_only", action="store_true", help="no training: load outputs/ckpt/<name> and write --emb")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N train items")
    p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
    main(p.parse_args())
