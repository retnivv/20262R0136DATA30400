"""Late-interaction (ColBERT-style) reranker over the hybrid top-K candidates.

Where it sits: the bi-encoder (finetune.py) keeps one vector per side, so it is cheap but coarse. The
cross-encoder (rerank.py) reads reviews and item together, so it is fine-grained but slow (hours for the
test set) and both sides share one 512-token input. Late interaction (Khattab & Zaharia 2020) is in between:
the two sides are encoded separately, every token keeps its own vector, and the score compares tokens:

    score(q, d) = sum_i a_i * max_j <q_i, d_j>        q_i: review tokens, d_j: item tokens (unit vectors)

Every review token looks for its best matching item token (MaxSim). Changes for this task:
  * a_i is a learned weight, softmax over the query tokens of a linear gate (zero-initialised = plain mean).
    ColBERT sums over ~32 query tokens; here a query is 5 reviews (median 370 tokens, p90 934) and most
    tokens say nothing about the product, so the model can learn which tokens count, and the weighted mean
    keeps short and long queries on one scale.
  * --query_mode reviews: every review is encoded alone (93% fit in 256 tokens), so no review is cut and the
    review order does not matter. --query_mode chunks: whole reviews packed into <= --c_budget tokens.
  * the two sides are marked with BERT's segment embeddings (reviews 0, item 1), like ColBERT's [Q] / [D].
  * --sym adds the other direction, sum_j b_j * max_i <q_i, d_j> (how much of the item the reviews support).
  * the softmax temperature is learned (log scale, starts at 30).
Training is listwise like the cross-encoder: 1 gold + (group-1) negatives from the query's hybrid candidates
(same sampling options as rerank.py), plus the items of the other queries in the batch as easy negatives.
Item token vectors are computed once, so scoring the candidates of all test queries takes minutes.

Writes outputs/cands/<name>_{val,test}_scores.npz in the format of rerank.py (idx, ce, hyb, w, depth; "ce" holds
the late-interaction score), so it can be added to the fusion as one more z-scored term.
Starts from bert-base-uncased (BookCorpus + Wikipedia, MLM + NSP); no public ColBERT checkpoint is used
(those are trained on MS MARCO).
"""
import argparse
import contextlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from utils import SEED, item_text, load_data, save_predictions, set_seed, train_val_split, write_submission


class LateEncoder(torch.nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name)
        h = self.bert.config.hidden_size
        self.proj = torch.nn.Linear(h, dim, bias=False)
        self.gate = torch.nn.Linear(h, 1)  # token weight; zeros = every token counts the same at the start
        torch.nn.init.zeros_(self.gate.weight)
        torch.nn.init.zeros_(self.gate.bias)
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(30.0)))
        self.float()

    def forward(self, batch):
        h = self.bert(**batch).last_hidden_state
        # unit vectors in fp32 (under bf16 autocast the normalisation would be too coarse)
        return F.normalize(self.proj(h).float(), dim=-1), self.gate(h).squeeze(-1).float()


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def pack(tok, q, budget):
    # whole reviews into chunks of <= budget tokens (a longer review is cut); same rule as finetune.py / rerank.py
    chunks, cur, n = [], [], 0
    for r in q["reviews"]:
        t = tok.tokenize(r["text"])[:budget]
        if cur and n + len(t) > budget:
            chunks.append(" ".join(cur)); cur, n = [], 0
        if t:
            cur.append(tok.convert_tokens_to_string(t)); n += len(t)
    if cur or not chunks:
        chunks.append(" ".join(cur))
    return chunks


class Late:
    def __init__(self, args, device, itext):
        self.args, self.device, self.itext = args, device, itext
        self.tok = AutoTokenizer.from_pretrained(args.init)
        self.model = LateEncoder(args.init, args.dim).to(device)
        self.skip = torch.tensor([self.tok.pad_token_id, self.tok.cls_token_id, self.tok.sep_token_id], device=device)

    def amp(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def tokenize(self, texts, max_len, seg):
        b = self.tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        b["token_type_ids"] = torch.full_like(b["input_ids"], seg)
        return {k: v.to(self.device) for k, v in b.items()}

    def units(self, q):
        if self.args.query_mode == "chunks":
            return pack(self.tok, q, self.args.c_budget)
        return [r["text"] for r in q["reviews"]] or [""]

    def q_max_len(self):
        return self.args.c_budget + 2 if self.args.query_mode == "chunks" else self.args.r_max_len

    def encode_queries(self, queries):
        """token vectors, gate values and token mask of every unit (review / chunk); off[k]:off[k+1] = units of query k"""
        us = [self.units(q) for q in queries]
        off = np.concatenate([[0], np.cumsum([len(u) for u in us])])
        b = self.tokenize([t for u in us for t in u], self.q_max_len(), 0)
        emb, gate = self.model(b)
        mask = ~torch.isin(b["input_ids"], self.skip)  # [CLS], [SEP], padding carry no review content
        return emb, gate, mask, off

    @staticmethod
    def one_query(emb, gate, mask, off, k):
        rows = slice(int(off[k]), int(off[k + 1]))
        m = mask[rows]
        if not m.any():  # empty reviews: fall back to the [CLS] vectors
            m = torch.zeros_like(m)
            m[:, 0] = True
        return emb[rows][m], gate[rows][m].float()

    def late_scores(self, e, g, d, dm, dg=None):
        """e (Lq, dim), g (Lq,) query gates; d (N, Ld, dim), dm (N, Ld) item token mask, dg (N, Ld) item gates -> (N,)"""
        sim = torch.einsum("qd,nld->qnl", e, d).masked_fill(~dm[None], -1e4)
        s = (torch.softmax(g, 0)[:, None] * sim.amax(-1).float()).sum(0)
        if self.args.sym:
            b = torch.softmax(dg.float().masked_fill(~dm, float("-inf")), -1)
            s = s + (b * sim.amax(0).float()).sum(-1)
        return s

    # ---- inference
    @torch.no_grad()
    def encode_items(self, item_idx):
        """token vectors of the given catalog items as one flat fp16 array + (start, length) per item"""
        self.model.eval()
        texts = [self.itext[i] for i in item_idx]
        order = np.argsort([len(t) for t in texts])  # similar lengths together -> less padding
        start, length = np.zeros(len(texts), np.int64), np.zeros(len(texts), np.int64)
        parts, gates, cur, t0 = [], [], 0, time.time()
        for n, s in enumerate(range(0, len(texts), self.args.eval_bs)):
            idx = order[s:s + self.args.eval_bs]
            b = self.tokenize([texts[i] for i in idx], self.args.p_max_len, 1)
            with self.amp():
                emb, gate = self.model(b)
            m = b["attention_mask"].bool()
            ln = m.sum(1).cpu().numpy()
            start[idx] = cur + np.concatenate([[0], np.cumsum(ln)[:-1]])
            length[idx] = ln
            cur += int(ln.sum())
            parts.append(emb[m].half().cpu().numpy())
            gates.append(gate[m].float().half().cpu().numpy())
            if (n + 1) % 100 == 0:
                print(f"  encoded {s + len(idx):,}/{len(texts):,} items ({time.time() - t0:.0f}s)", flush=True)
        return np.concatenate(parts), np.concatenate(gates), start, length

    @torch.no_grad()
    def rerank(self, queries, idx):
        """late-interaction score of every (query, candidate) pair; idx (n_query, depth) catalog positions"""
        self.model.eval()
        t0 = time.time()
        uniq = np.unique(idx)
        flat, fgate, start, length = self.encode_items(uniq)
        slot = np.full(len(self.itext), -1, np.int64)
        slot[uniq] = np.arange(len(uniq))
        print(f"  {len(uniq):,} items -> {len(flat):,} token vectors, {flat.nbytes / 2**30:.2f} GB ({time.time() - t0:.0f}s)",
              flush=True)
        out = np.empty(idx.shape, np.float32)
        for s in range(0, len(queries), self.args.eval_qbs):
            qs = queries[s:s + self.args.eval_qbs]
            with self.amp():
                emb, gate, mask, off = self.encode_queries(qs)
            for k in range(len(qs)):
                e, g = self.one_query(emb, gate, mask, off, k)
                c = slot[idx[s + k]]
                ln = length[c]
                ar = np.arange(ln.max())[None]
                m = ar < ln[:, None]
                pos = np.where(m, start[c][:, None] + ar, 0)
                d = torch.from_numpy(flat[pos]).to(self.device).float()
                dg = torch.from_numpy(fgate[pos]).to(self.device) if self.args.sym else None
                out[s + k] = self.late_scores(e, g, d, torch.from_numpy(m).to(self.device), dg).cpu().numpy()
            if (s // self.args.eval_qbs + 1) % 100 == 0:
                print(f"  scored {s + len(qs):,}/{len(queries):,} queries ({time.time() - t0:.0f}s)", flush=True)
        return out


def main(args):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    cdir = Path(args.cands_dir) if args.cands_dir else out / "cands"
    catalog, train, test = load_data(args.data_dir)
    train, val = train_val_split(train)
    item_ids = np.array([it["item_id"] for it in catalog])
    pos_of = {iid: i for i, iid in enumerate(item_ids)}
    late = Late(args, device, [item_text(it) for it in catalog])
    model = late.model
    if args.grad_ckpt:  # recompute activations in backward: fits the batch on an 8 GB GPU
        model.bert.gradient_checkpointing_enable()
    if args.ckpt_in:
        model.load_state_dict(torch.load(args.ckpt_in, map_location=device))
        print(f"loaded weights from {args.ckpt_in}")

    def load_cands(split, queries):
        c = np.load(cdir / f"{args.cands}_{split}.npz")
        assert c["qids"].tolist() == [q["query_id"] for q in queries], f"{split}: candidate order mismatch"
        return c

    def hybrid_of(c, n=None):
        a = float(c["alpha"])
        return (a * c["bm25"][:n, :args.depth] + (1 - a) * c["dense"][:n, :args.depth]).astype(np.float32)

    args.depth = max(args.depths)
    va_c = load_cands("val", val)
    if args.val_limit:  # quick checks only
        val = val[:args.val_limit]
    va_idx, va_hyb = va_c["idx"][:len(val), :args.depth], hybrid_of(va_c, len(val))
    gold_val = np.array([pos_of[q["item_id"]] for q in val])

    def recall(s, idx, k, d):
        top = np.take_along_axis(idx[:, :d], np.argsort(-s[:, :d], axis=1)[:, :k], axis=1)
        return float((top == gold_val[:, None]).any(1).mean())

    def fused(li, hyb, w, d):
        return zscore(li[:, :d]) + w * zscore(hyb[:, :d])

    def save_ckpt():
        if not args.no_ckpt:
            ckpt = out / "ckpt" / args.name
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt / "model.pt")
            late.tok.save_pretrained(ckpt)
            (ckpt / "colbert.json").write_text(json.dumps(
                {k: getattr(args, k) for k in ("init", "dim", "query_mode", "r_max_len", "c_budget", "p_max_len", "sym")},
                indent=2))

    # ---- train
    curve = []
    if args.epochs:
        tr_idx = load_cands("train", train)["idx"][:, :args.neg_depth]
        if args.train_limit:  # small runs for comparing settings; same first-N queries every time
            train, tr_idx = train[:args.train_limit], tr_idx[:args.train_limit]
        gold = np.array([pos_of[q["item_id"]] for q in train])
        slow = [p for n, p in model.named_parameters() if n.startswith(("bert.", "proj."))]
        opt = torch.optim.AdamW([{"params": slow, "lr": args.lr, "weight_decay": 0.01},
                                 {"params": list(model.gate.parameters()), "lr": args.gate_lr, "weight_decay": 0.0},
                                 {"params": [model.log_scale], "lr": args.scale_lr, "weight_decay": 0.0}])
        steps = math.ceil(len(train) / args.bs) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        rng = np.random.default_rng(SEED)
        gen = torch.Generator().manual_seed(SEED)  # which query tokens are kept when a query has more than --q_tok_train
        # --neg_dedup J: a candidate whose title shares >= J (Jaccard of word sets) with the gold title is likely the
        # same product in another size / colour, so it is not used as a negative (as in rerank.py)
        ttok = [set(re.findall(r"[a-z0-9]+", (it.get("title") or "").lower())) for it in catalog] if args.neg_dedup else None

        def not_dup(g, cands):
            if not args.neg_dedup:
                return cands
            keep = [c for c in cands if len(ttok[g] & ttok[c]) < args.neg_dedup * max(1, len(ttok[g] | ttok[c]))]
            return np.array(keep if keep else list(cands), dtype=cands.dtype)

        def negatives(i):
            hi, lo = tr_idx[i][:args.neg_top], tr_idx[i][args.neg_top:]
            hi, lo = not_dup(gold[i], hi[hi != gold[i]]), not_dup(gold[i], lo[lo != gold[i]])
            k = min(args.neg_top_k, args.group - 1, len(hi))
            return np.concatenate([rng.choice(hi, k, replace=False),
                                   rng.choice(lo, min(args.group - 1 - k, len(lo)), replace=False)])

        print(f"late interaction {args.init} dim={args.dim} query_mode={args.query_mode} sym={args.sym} train={len(train):,} "
              f"bs={args.bs} group={args.group} in_batch={args.in_batch} negatives from {args.cands} top-{args.neg_depth}, {steps} steps")
        for ep in range(args.epochs):
            model.train()
            perm = rng.permutation(len(train))
            t0, run_loss = time.time(), 0.0
            for step, s in enumerate(range(0, len(perm), args.bs)):
                bi = perm[s:s + args.bs]
                docs, doff = [], [0]  # doff[k]:doff[k+1] = items of the k-th query, gold first
                for i in bi:
                    docs += [gold[i], *negatives(i)]
                    doff.append(len(docs))
                docs_t = torch.tensor(docs, device=device)
                with late.amp():
                    emb, gate, mask, off = late.encode_queries([train[i] for i in bi])
                    db = late.tokenize([late.itext[c] for c in docs], args.p_max_len, 1)
                    d, dg = model(db)
                    dm = db["attention_mask"].bool()
                    scale = model.log_scale.clamp(math.log(5.0), math.log(100.0)).exp()
                    loss = 0.0
                    for k, i in enumerate(bi):
                        e, g = late.one_query(emb, gate, mask, off, k)
                        if len(e) > args.q_tok_train:
                            sel = torch.randperm(len(e), generator=gen)[:args.q_tok_train].to(device)
                            e, g = e[sel], g[sel]
                        if args.in_batch:  # every item in the batch is a candidate; copies of the gold item are masked
                            sc = late.late_scores(e, g, d, dm, dg)
                            bad = docs_t == int(gold[i])
                            bad[doff[k]] = False
                            logits = (scale * sc).masked_fill(bad, float("-inf"))
                            target = doff[k]
                        else:
                            r = slice(doff[k], doff[k + 1])
                            logits, target = scale * late.late_scores(e, g, d[r], dm[r], dg[r]), 0
                        loss = loss + F.cross_entropy(logits[None], torch.tensor([target], device=device)) / len(bi)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                run_loss += loss.item()
                if (step + 1) % args.log_every == 0:
                    print(f"ep {ep + 1} step {step + 1}/{math.ceil(len(perm) / args.bs)} loss {run_loss / args.log_every:.4f} "
                          f"scale {scale.item():.1f} ({time.time() - t0:.0f}s)", flush=True)
                    run_loss = 0.0
            save_ckpt()  # every epoch (a stopped run keeps the last finished epoch)
            if args.eval_every_epoch and ep < args.epochs - 1:
                d0 = min(args.depths)
                li = late.rerank(val, va_idx[:, :d0])
                row = {"epoch": ep + 1, "depth": d0, "alone": recall(li, va_idx, 10, d0),
                       "w=1": recall(fused(li, va_hyb, 1.0, d0), va_idx, 10, d0)}
                curve.append(row)
                print(f"[val] ep {ep + 1} {args.name}  depth {d0}  late only R@10={row['alone']:.4f}  "
                      f"late+hybrid(w=1) R@10={row['w=1']:.4f}", flush=True)
        del opt, sched
        if device == "cuda":
            torch.cuda.empty_cache()

    # ---- val
    t0 = time.time()
    li = late.rerank(val, va_idx)
    print(f"val scored ({time.time() - t0:.0f}s)")
    print(f"[val] hybrid (before rerank)  R@1={recall(va_hyb, va_idx, 1, args.depth):.4f}  "
          f"R@10={recall(va_hyb, va_idx, 10, args.depth):.4f}")
    res = {}
    for d in sorted(args.depths):
        for w in args.weights:
            s = li if w == 0 else fused(li, va_hyb, w, d)
            res[(d, w)] = (recall(s, va_idx, 10, d), recall(s, va_idx, 1, d))
            print(f"[val] {args.name} depth={d} w={w}  R@1={res[(d, w)][1]:.4f}  R@10={res[(d, w)][0]:.4f}", flush=True)
    bd, best = max(res, key=res.get)
    print(f"best depth = {bd}, w = {best} (w=0 is the late-interaction score alone)")
    (out / "cands").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cands" / f"{args.name}_val_scores.npz", idx=va_idx, ce=li, hyb=va_hyb, w=best, depth=args.depth)
    top = np.take_along_axis(va_idx[:, :bd], np.argsort(-(li[:, :bd] if best == 0 else fused(li, va_hyb, best, bd)), axis=1)[:, :10], axis=1)
    save_predictions(out / f"{args.name}_val_top10.json", [q["query_id"] for q in val], item_ids[top].tolist())
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}_result.json").write_text(json.dumps(
        {"args": vars(args), "curve": curve, "depth": bd, "w": best, "R@10": res[(bd, best)][0], "R@1": res[(bd, best)][1],
         "grid": [{"depth": d, "w": w, "R@10": r[0], "R@1": r[1]} for (d, w), r in res.items()]}, indent=2))
    if args.skip_test:
        return

    # ---- test: every candidate down to the deepest --depths value (scoring is cheap; the fusion picks the depth)
    te_c = load_cands("test", test)
    te_idx, te_hyb = te_c["idx"][:, :args.depth], hybrid_of(te_c)
    t0 = time.time()
    li = late.rerank(test, te_idx)
    print(f"test scored ({time.time() - t0:.0f}s)")
    np.savez_compressed(out / "cands" / f"{args.name}_test_scores.npz", idx=te_idx, ce=li, hyb=te_hyb, w=best, depth=args.depth)
    s = li[:, :bd] if best == 0 else fused(li, te_hyb, best, bd)
    pred = item_ids[np.take_along_axis(te_idx[:, :bd], np.argsort(-s, axis=1)[:, :10], axis=1)].tolist()
    qids = [q["query_id"] for q in test]
    save_predictions(out / f"{args.name}_test_top10.json", qids, pred)
    write_submission(out / "submissions" / f"{args.student_id}_{args.name}.csv", qids, pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cands_dir", default=None, help="folder of the candidate files (default <out_dir>/cands)")
    p.add_argument("--name", default="colbert")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--cands", default="hybrid_c510", help="prefix of <cands_dir>/<prefix>_{train,val,test}.npz")
    p.add_argument("--init", default="bert-base-uncased")
    p.add_argument("--dim", type=int, default=128, help="size of a token vector")
    p.add_argument("--query_mode", choices=["reviews", "chunks"], default="reviews")
    p.add_argument("--r_max_len", type=int, default=256, help="reviews mode: tokens per review")
    p.add_argument("--c_budget", type=int, default=510, help="chunks mode: tokens per chunk")
    p.add_argument("--p_max_len", type=int, default=256, help="item text")
    p.add_argument("--sym", action="store_true", help="add the item -> reviews direction")
    p.add_argument("--q_tok_train", type=int, default=640, help="training: at most this many query tokens (random subset)")
    p.add_argument("--in_batch", type=int, default=1, help="1: all items in the batch are candidates, 0: own group only")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    p.add_argument("--no_ckpt", action="store_true", help="do not save the trained model (quick comparisons)")
    p.add_argument("--ckpt_in", default=None, help="model.pt trained earlier by this script (use with --epochs 0)")
    p.add_argument("--train_limit", type=int, default=0, help="train on the first N train queries only")
    p.add_argument("--val_limit", type=int, default=0, help="score only the first N val queries (quick checks)")
    p.add_argument("--depths", type=int, nargs="+", default=[30, 50, 100], help="val is reported for each depth")
    p.add_argument("--neg_depth", type=int, default=30, help="sample training negatives from this many")
    p.add_argument("--neg_top", type=int, default=10, help="the 'hard' part is ranks 1..neg_top")
    p.add_argument("--neg_top_k", type=int, default=3, help="negatives per query drawn from hybrid ranks 1..neg_top")
    p.add_argument("--neg_dedup", type=float, default=0.5,
                   help="skip negatives whose title word-set Jaccard with the gold title is >= this (0 = off)")
    p.add_argument("--group", type=int, default=8, help="1 gold + group-1 negatives per query")
    p.add_argument("--bs", type=int, default=16, help="queries per step (items = bs * group)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--gate_lr", type=float, default=1e-4)
    p.add_argument("--scale_lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--eval_bs", type=int, default=128, help="items per forward pass at scoring time")
    p.add_argument("--eval_qbs", type=int, default=16, help="queries per forward pass at scoring time")
    p.add_argument("--eval_every_epoch", action="store_true")
    p.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--skip_test", action="store_true")
    main(p.parse_args())
