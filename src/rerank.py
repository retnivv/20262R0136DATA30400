"""Cross-encoder reranker over the hybrid top-K candidates.

The 5 reviews and one item text go through the encoder together ([CLS] reviews [SEP] item),
and a linear head on [CLS] gives the score. Training is listwise: for each train query a
group of 1 gold + (group-1) negatives sampled from its hybrid candidates, softmax over the
group. At test time only the top `depth` hybrid candidates are rescored, and the final score
can mix in the hybrid score: z(ce) + w * z(hybrid), w picked on val.

--init can be a plain encoder (a new linear head is trained on BERT's pooled [CLS] output, which
BERT's next-sentence objective already trained on sentence pairs) or a ready-made reranker
checkpoint (its trained head is kept). MS MARCO rerankers are on hold until the TA confirms them.
--zero_shot skips training and scores val/test with the model as downloaded.
"""
import argparse
import contextlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from utils import (SEED, item_text, load_data, query_text, save_predictions, set_seed,
                   smoke_subset, train_val_split, write_submission)


class CrossEncoder(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        archs = AutoConfig.from_pretrained(name).architectures or []
        # a reranker checkpoint already has a trained relevance head; keep it
        self.has_head = any(a.endswith("ForSequenceClassification") for a in archs)
        if self.has_head:
            self.ce = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
        else:
            self.bert = AutoModel.from_pretrained(name)
            self.use_pooler = "e5" not in name and getattr(self.bert, "pooler", None) is not None
            self.head = torch.nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, batch):
        if self.has_head:
            return self.ce(**batch).logits[:, 0]
        out = self.bert(**batch)
        # BERT's pooler (dense + tanh on [CLS]) was trained with next-sentence prediction;
        # e5 never trained it, so fall back to the raw [CLS] state there
        h = out.pooler_output if self.use_pooler else out.last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def main(args):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" \
        else contextlib.nullcontext
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    if args.limit:
        catalog, train, val, test = smoke_subset(catalog, train, val, test, args.limit)
    item_ids = np.array([it["item_id"] for it in catalog])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    itext = [item_text(it) for it in catalog]
    out = Path(args.out_dir)

    def load_cands(split, queries):
        c = np.load(out / "cands" / f"{args.cands}_{split}.npz")
        assert c["qids"].tolist() == [q["query_id"] for q in queries], f"{split}: candidate order mismatch"
        return c

    tok = AutoTokenizer.from_pretrained(args.init)
    model = CrossEncoder(args.init).to(device)
    print(f"{args.init}: " + ("pretrained reranker head" if model.has_head else
                             "new linear head on " + ("pooled [CLS]" if model.use_pooler else "[CLS]")))
    if args.zero_shot:
        args.epochs = 0

    def tokenize(qs, its):
        b = tok(qs, its, max_length=args.max_len, truncation="longest_first", padding=True,
                return_tensors="pt")
        return {k: v.to(device) for k, v in b.items()}

    @torch.no_grad()
    def score_pairs(qs, its):
        model.eval()
        order = np.argsort([len(a) + len(b) for a, b in zip(qs, its)])
        res = np.empty(len(qs), dtype=np.float32)
        t0 = time.time()
        for n, s in enumerate(range(0, len(qs), args.eval_bs)):
            idx = order[s:s + args.eval_bs]
            with amp():
                res[idx] = model(tokenize([qs[i] for i in idx], [its[i] for i in idx])).float().cpu().numpy()
            if (n + 1) % 500 == 0:
                print(f"  scored {s + len(idx):,}/{len(qs):,} pairs ({time.time() - t0:.0f}s)", flush=True)
        return res

    def rerank(queries, cands):
        idx = cands["idx"][:, :args.depth]
        qs = [query_text(q) for q in queries]
        ce = score_pairs([qs[i] for i in range(len(queries)) for _ in range(idx.shape[1])],
                         [itext[c] for c in idx.ravel()]).reshape(idx.shape)
        a = float(cands["alpha"])
        hyb = (a * cands["bm25"][:, :args.depth] + (1 - a) * cands["dense"][:, :args.depth]).astype(np.float32)
        return idx, ce, hyb

    def ranked(idx, ce, hyb, w):
        s = zscore(ce) + w * zscore(hyb)
        return np.take_along_axis(idx, np.argsort(-s, axis=1), axis=1)

    va_c = load_cands("val", val)
    gold_val = np.array([pos_of[q["item_id"]] for q in val])

    def recall(top, k):
        return float((top[:, :k] == gold_val[:, None]).any(axis=1).mean())

    # ---- train (skipped with --zero_shot: epochs = 0, the loop below does nothing)
    if args.epochs:
        tr_c = load_cands("train", train)
        tr_idx = tr_c["idx"][:, :args.neg_depth]
        gold = np.array([pos_of[q["item_id"]] for q in train])
        qtext = [query_text(q) for q in train]
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = math.ceil(len(train) / args.qbs) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        rng = np.random.default_rng(SEED)
        print(f"cross-encoder {args.init} train={len(train):,} group={args.group} "
              f"negatives from hybrid top-{args.neg_depth}, {steps} steps")

    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(train))
        t0, run_loss = time.time(), 0.0
        for step, s in enumerate(range(0, len(perm), args.qbs)):
            bi = perm[s:s + args.qbs]
            qs, its = [], []
            for i in bi:
                negs = tr_idx[i][tr_idx[i] != gold[i]]
                pick = rng.choice(negs, min(args.group - 1, len(negs)), replace=False)
                for c in [gold[i], *pick]:
                    qs.append(qtext[i])
                    its.append(itext[c])
            with amp():
                logits = model(tokenize(qs, its)).float().view(len(bi), -1)
            loss = F.cross_entropy(logits, torch.zeros(len(bi), dtype=torch.long, device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % args.log_every == 0:
                print(f"ep {ep + 1} step {step + 1}/{math.ceil(len(perm) / args.qbs)} "
                      f"loss {run_loss / args.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
        if not args.limit:
            ckpt = out / "ckpt" / args.name
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt / "model.pt")
            tok.save_pretrained(ckpt)
        if args.eval_every_epoch and ep < args.epochs - 1:
            idx, ce, hyb = rerank(val, va_c)
            print(f"[val] ep {ep + 1} {args.name}  ce only R@10={recall(ranked(idx, ce, hyb, 0.0), 10):.4f}  "
                  f"ce+hybrid(w=1) R@10={recall(ranked(idx, ce, hyb, 1.0), 10):.4f}", flush=True)

    # ---- val: CE alone vs CE + hybrid
    t0 = time.time()
    idx, ce, hyb = rerank(val, va_c)
    print(f"val reranked ({time.time() - t0:.0f}s)")
    print(f"[val] hybrid top-{args.depth} (before rerank)  R@1={recall(idx, 1):.4f}  "
          f"R@10={recall(idx, 10):.4f}  R@{args.depth}={recall(idx, args.depth):.4f}")
    res = {}
    for w in args.weights:
        top = ranked(idx, ce, hyb, w)
        res[w] = (recall(top, 10), recall(top, 1))  # ties on R@10 go to the better R@1
        print(f"[val] {args.name} w={w}  R@1={res[w][1]:.4f}  R@10={res[w][0]:.4f}", flush=True)
    best = max(res, key=res.get)
    print(f"chosen w = {best} (w=0 is the cross-encoder alone)")
    np.savez_compressed(out / "cands" / f"{args.name}_val_scores.npz", idx=idx, ce=ce, hyb=hyb)
    vq = [q["query_id"] for q in val]
    save_predictions(out / f"{args.name}_val_top10.json", vq, item_ids[ranked(idx, ce, hyb, best)[:, :10]].tolist())
    if args.skip_test:
        return

    # ---- test
    te_c = load_cands("test", test)
    t0 = time.time()
    idx, ce, hyb = rerank(test, te_c)
    print(f"test reranked ({time.time() - t0:.0f}s)")
    np.savez_compressed(out / "cands" / f"{args.name}_test_scores.npz", idx=idx, ce=ce, hyb=hyb)
    qids = [q["query_id"] for q in test]
    for tag, w in (("", best), ("_only", 0.0)):
        pred = item_ids[ranked(idx, ce, hyb, w)[:, :10]].tolist()
        save_predictions(out / f"{args.name}{tag}_test_top10.json", qids, pred)
        if not args.limit:
            write_submission(out / "submissions" / f"{args.student_id}_{args.name}{tag}.csv", qids, pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--name", default="rerank_bert")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--cands", default="hybrid_bert", help="prefix of outputs/cands/<prefix>_{train,val,test}.npz")
    p.add_argument("--init", default="bert-base-uncased")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--depth", type=int, default=30, help="rerank this many hybrid candidates")
    p.add_argument("--neg_depth", type=int, default=30, help="sample training negatives from this many")
    p.add_argument("--group", type=int, default=8, help="1 gold + group-1 negatives per query")
    p.add_argument("--qbs", type=int, default=4, help="queries per step (pairs = qbs * group)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--zero_shot", action="store_true", help="no training, score with --init as is")
    p.add_argument("--eval_every_epoch", action="store_true")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip_test", action="store_true")
    main(p.parse_args())
