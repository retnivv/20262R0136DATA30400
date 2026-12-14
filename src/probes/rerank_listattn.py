"""Cross-encoder + a self-attention layer over the candidates of a query, trained together (pilot, 2026-12-14).
A copy of src/rerank.py with one addition, --list_layers N (0 = exactly rerank.py). User question: join the GNN and
the cross-encoder into one model instead of training a GNN on top of frozen scores.

The cross-encoder scores every (reviews, item) pair on its own, so it never sees the competing candidates. Here
the pooled [CLS] vectors of the candidates of one query go through N transformer encoder layers without positions
(self-attention over a set = a GAT layer on the complete candidate graph; HLATR, 2022, does this on top of a
reranker), and a linear output, started at 0, is added to the cross-encoder logit:
    score(q, i) = head(h_i) + out(attention(proj(h_1), ..., proj(h_K)))_i
With review chunks the layer runs once per chunk (the candidates' vectors for that chunk), and the chunk scores are
pooled with logsumexp as before. Training lists have --group candidates (1 gold + negatives), val / test lists
--depth candidates. BERT and the layer are trained by the same listwise loss on the train queries (the layer has its
own learning rate, --list_lr). Saved next to the usual files: <name>_val_base.npy, the scores of the same model
without the layer's term; <name>_val_pairs.npz (per-pair logits and vectors) and <name>_list.pt (the layer).

The text below is the docstring of src/rerank.py.

Cross-encoder reranker over the hybrid top-K candidates.

The 5 reviews and one item text go through the encoder together ([CLS] reviews [SEP] item),
and a linear head on [CLS] gives the score. Training is listwise: for each train query a
group of 1 gold + (group-1) negatives sampled from its hybrid candidates, softmax over the
group. At test time only the top `depth` hybrid candidates are rescored, and the final score
can mix in the hybrid score: z(ce) + w * z(hybrid), w picked on val.

--init can be a plain encoder (a new linear head is trained on BERT's pooled [CLS] output, which
BERT's next-sentence objective already trained on sentence pairs) or a ready-made reranker
checkpoint (its trained head is kept). MS MARCO rerankers are on hold until the TA confirms them.
--zero_shot skips training and scores val/test with the model as downloaded (or, with --ckpt_in,
with a cross-encoder trained earlier by this script).
--depths 30 50 scores the top-50 once and reports val for depth 30 and 50; depth and w are picked on val.
--pseudo adds pseudo-labelled val/test queries (self_train.py) to the training queries.
--query_mode per_review cuts every review to a fair share of --q_budget tokens, so all 5 reviews
reach the model (the default concat + longest_first cut drops the last reviews of long queries);
the item text then gets the rest of --max_len.
--query_mode chunks keeps (almost) every review: whole reviews are packed into chunks of at most
--q_budget tokens, every chunk is scored with the item, and the chunk scores are pooled with
logsumexp (a soft max, in the spirit of BERT-MaxP/SumP passage aggregation). Training applies the
listwise loss to the pooled scores (at most --max_chunks_train chunks per query per step).
--neg_top_k k draws k of the negatives from hybrid ranks 1..--neg_top (harder) and the rest below;
--neg_dedup skips near-duplicates of the gold item (same title words) as negatives.
--train_shuffle / --drop_review_p: training-time augmentation of the review set (order, one left out).
--clean_text removes markup from reviews and item text before the CE sees them.
--tta K averages the CE scores of K review orders at val/test time (test-time augmentation).
--patience P scores val after every epoch and keeps the best epoch (early stopping after P epochs without gain).
--micro_q splits each optimizer step into forward/backward passes of that many queries (same
gradient, less GPU memory).
"""
import argparse
import contextlib
import gc
import hashlib
import html
import json
import re
import math
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from utils import (SEED, item_text, load_data, load_pseudo, query_text, save_predictions, set_seed,
                   smoke_subset, train_val_split, write_submission)


class ListHead(torch.nn.Module):
    """self-attention over the candidates of one list; the output starts at 0, so the model starts as the plain CE"""
    def __init__(self, d_in, layers, d=256, heads=4):
        super().__init__()
        self.proj = torch.nn.Linear(d_in, d)
        layer = torch.nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.out = torch.nn.Linear(d, 1)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)

    def forward(self, v):  # (lists, candidates, d) projected vectors -> (lists, candidates)
        return self.out(self.norm(self.enc(v))).squeeze(-1)


class CrossEncoder(torch.nn.Module):
    def __init__(self, name, raw_cls=False, list_layers=0):
        super().__init__()
        archs = AutoConfig.from_pretrained(name).architectures or []
        # a reranker checkpoint already has a trained relevance head; keep it
        self.has_head = any(a.endswith("ForSequenceClassification") for a in archs)
        if self.has_head:
            self.ce = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
        else:
            self.bert = AutoModel.from_pretrained(name)
            # raw_cls: skip the pooler (roberta-base ships none, so transformers would add an untrained one)
            self.use_pooler = not raw_cls and "e5" not in name and getattr(self.bert, "pooler", None) is not None
            self.head = torch.nn.Linear(self.bert.config.hidden_size, 1)
            # created after the head, so the head starts from the same random numbers as in rerank.py
            self.list = ListHead(self.bert.config.hidden_size, list_layers) if list_layers else None
        # transformers 5 loads weights in the checkpoint's stored dtype; deberta-v3 ships fp16,
        # and AdamW on fp16 weights gave nan from the first steps. Keep fp32 master weights
        # (bf16 autocast still does the matmuls).
        self.float()

    def forward(self, batch, with_vec=False):
        if self.has_head:
            return self.ce(**batch).logits[:, 0]
        out = self.bert(**batch)
        # BERT's pooler (dense + tanh on [CLS]) was trained with next-sentence prediction;
        # e5 never trained it, so fall back to the raw [CLS] state there
        h = out.pooler_output if self.use_pooler else out.last_hidden_state[:, 0]
        if with_vec:  # logit and the vector the list layer reads
            return self.head(h).squeeze(-1), self.list.proj(h)
        return self.head(h).squeeze(-1)


_NOISE = [
    (re.compile(r"\[\[ASIN:\w+\s*([^\]]*)\]\]"), r" \1 "),   # product link: keep the product name, drop the ID
    (re.compile(r"\[\[VIDEOID:[^\]]*\]\]"), " "),             # embedded video placeholder
    (re.compile(r"https?://\S+|www\.\S+"), " "),              # URLs
    (re.compile(r"</?[a-zA-Z][^>]{0,40}>"), " "),             # <br />, <b>, ...
    (re.compile(r"\s+"), " "),
]


def clean_text(s):
    # --clean_text: markup carries no meaning but costs tokens (<br /> is in 19% of reviews)
    s = html.unescape(s)
    for pat, rep in _NOISE:
        s = pat.sub(rep, s)
    return s.strip()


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
    if args.clean_text:  # CE inputs only; the hybrid candidates were made from the raw text
        itext = [clean_text(t) for t in itext]
        for q in train + val + test:
            q["reviews"] = [dict(r, text=clean_text(r["text"])) for r in q["reviews"]]
    out = Path(args.out_dir)

    def load_cands(split, queries):
        c = np.load(out / "cands" / f"{args.cands}_{split}.npz")
        assert c["qids"].tolist() == [q["query_id"] for q in queries], f"{split}: candidate order mismatch"
        return c

    va_c = load_cands("val", val)
    if args.val_limit:  # quick checks only: score the first N val queries
        n_full = len(val)
        val = val[:args.val_limit]
        va_c = {k: (v[:args.val_limit] if v.ndim and v.shape[0] == n_full else v) for k, v in va_c.items()}

    tok = AutoTokenizer.from_pretrained(args.init)
    model = CrossEncoder(args.init, args.raw_cls, args.list_layers).to(device)
    use_list = bool(args.list_layers)
    assert not use_list or (args.query_mode == "chunks" and not model.has_head), "--list_layers needs --query_mode chunks"
    base_scores = {}
    if args.grad_ckpt:  # recompute activations in backward: less GPU memory, ~30% slower
        (model.ce if model.has_head else model.bert).gradient_checkpointing_enable()
    if args.ckpt_in:
        model.load_state_dict(torch.load(args.ckpt_in, map_location=device))
        print(f"loaded cross-encoder weights from {args.ckpt_in}")
    print(f"{args.init}: " + ("pretrained reranker head" if model.has_head else
                             "new linear head on " + ("pooled [CLS]" if model.use_pooler else "[CLS]")))
    if args.zero_shot:
        args.epochs = 0
    args.depth = max(args.depths)

    def fit_reviews(q):
        # water-filling: short reviews keep everything, long ones share what is left
        toks = [tok.tokenize(r["text"]) for r in q["reviews"]]
        left, keep = args.q_budget, [0] * len(toks)
        for n, i in enumerate(sorted(range(len(toks)), key=lambda i: len(toks[i]))):
            keep[i] = min(len(toks[i]), left // (len(toks) - n))
            left -= keep[i]
        return " ".join(tok.convert_tokens_to_string(t[:k]) for t, k in zip(toks, keep) if k)

    def pack_reviews(q):
        # whole reviews, greedily packed into chunks of <= q_budget tokens (a longer review is cut)
        chunks, cur, n = [], [], 0
        for r in q["reviews"]:
            t = tok.tokenize(r["text"])[:args.q_budget]
            if cur and n + len(t) > args.q_budget:
                chunks.append(" ".join(cur)); cur, n = [], 0
            if t:
                cur.append(tok.convert_tokens_to_string(t)); n += len(t)
        if cur or not chunks:
            chunks.append(" ".join(cur))
        return chunks

    qcache = {}

    def qtext_of(q, tta=0):
        # concat / per_review: one string per query; chunks: a list of strings.
        # tta > 0: same reviews in another fixed order (seeded per pass), for test-time augmentation
        if tta:
            perm = np.random.default_rng([SEED, tta, zlib.crc32(q["query_id"].encode())]) \
                .permutation(len(q["reviews"]))
            q = dict(q, reviews=[q["reviews"][j] for j in perm])
        if args.query_mode == "concat":
            return query_text(q)
        key = (q["query_id"], tta)
        if key not in qcache:
            qcache[key] = fit_reviews(q) if args.query_mode == "per_review" else pack_reviews(q)
        return qcache[key]

    def pool_np(x, starts):
        # logsumexp over each query-item group of chunk scores (groups are contiguous)
        m = np.maximum.reduceat(x, starts)
        return np.log(np.add.reduceat(np.exp(x - np.repeat(m, np.diff(np.append(starts, len(x))))), starts)) + m

    def tokenize(qs, its):
        trunc = "longest_first" if args.query_mode == "concat" else "only_second"
        b = tok(qs, its, max_length=args.max_len, truncation=trunc, padding=True,
                return_tensors="pt")
        return {k: v.to(device) for k, v in b.items()}

    def free_gpu(tag):
        # after training, gradients and cached activation blocks stay on the GPU; on an 8 GB card
        # the scoring batches then spilled into shared memory and ran 4-12x slower
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            print(f"  [{tag}] GPU memory in use {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

    @torch.no_grad()
    def score_pairs(qs, its):
        model.eval()
        order = np.argsort([len(a) + len(b) for a, b in zip(qs, its)])
        res = np.empty(len(qs), dtype=np.float32)
        vec = np.empty((len(qs), model.list.proj.out_features), dtype=np.float16) if use_list else None
        t0 = time.time()
        for n, s in enumerate(range(0, len(qs), args.eval_bs)):
            idx = order[s:s + args.eval_bs]
            with amp():
                o = model(tokenize([qs[i] for i in idx], [its[i] for i in idx]), use_list)
            if use_list:
                res[idx], vec[idx] = o[0].float().cpu().numpy(), o[1].float().cpu().numpy()
            else:
                res[idx] = o.float().cpu().numpy()
            if (n + 1) % 500 == 0:
                print(f"  scored {s + len(idx):,}/{len(qs):,} pairs ({time.time() - t0:.0f}s)", flush=True)
        return (res, vec) if use_list else res

    @torch.no_grad()
    def list_term(vec, n_chunks, k):
        # pairs are laid out query by query, candidate by candidate, chunk by chunk; the layer sees, for every
        # chunk of a query, the k candidates' vectors of that chunk
        model.eval()
        out, p = np.empty(len(vec), dtype=np.float32), 0
        for c in n_chunks:
            v = torch.as_tensor(vec[p:p + k * c].astype(np.float32), device=device).view(k, c, -1).transpose(0, 1)
            out[p:p + k * c] = model.list(v).transpose(0, 1).reshape(-1).float().cpu().numpy()
            p += k * c
        return out

    def score_once(queries, idx, tta=0):
        qs = [qtext_of(q, tta) for q in queries]
        if args.query_mode == "chunks":
            fq, fi, starts = [], [], []
            for i in range(len(queries)):
                for c in idx[i]:
                    starts.append(len(fq))
                    fq += qs[i]
                    fi += [itext[c]] * len(qs[i])
            print(f"  {len(fq):,} chunk-item pairs ({len(fq) / idx.size:.2f} chunks per query)", flush=True)
            if use_list:
                sc, vec = score_pairs(fq, fi)
                base_scores[tta] = pool_np(sc, np.array(starts)).reshape(idx.shape).astype(np.float32)
                d = list_term(vec, [len(x) for x in qs], idx.shape[1])
                if tta == 0:  # kept for checks after the run (other list sizes) without scoring again
                    base_scores["pairs"] = dict(logit=sc, vec=vec, n_chunks=np.array([len(x) for x in qs]))
                print(f"  list layer: mean |term| {np.abs(d).mean():.3f} (logit std {sc.std():.3f})", flush=True)
                return pool_np(sc + d, np.array(starts)).reshape(idx.shape).astype(np.float32)
            return pool_np(score_pairs(fq, fi), np.array(starts)).reshape(idx.shape).astype(np.float32)
        return score_pairs([qs[i] for i in range(len(queries)) for _ in range(idx.shape[1])],
                           [itext[c] for c in idx.ravel()]).reshape(idx.shape)

    def rerank(queries, cands, split="val"):
        idx = cands["idx"][:, :args.depth]
        # --tta K: score K review orders (pass 0 = original order) and average the CE scores.
        # Each pass is saved as it finishes, so a stopped run still leaves the passes done so far.
        # --tta_resume: reuse passes already saved under this --name (same model and settings assumed).
        passes = []
        for t in range(args.tta):
            t0 = time.time()
            f = out / "cands" / f"{args.name}_{split}_tta{t}.npy"
            if args.tta > 1 and args.tta_resume and f.exists():
                passes.append(np.load(f))
                assert passes[-1].shape == idx.shape, f"{f}: shape {passes[-1].shape} != {idx.shape}"
                print(f"  TTA pass {t + 1}/{args.tta} loaded from {f.name}", flush=True)
                continue
            passes.append(score_once(queries, idx, t))
            if args.tta > 1:
                np.save(f, passes[-1])
                print(f"  TTA pass {t + 1}/{args.tta} done ({time.time() - t0:.0f}s)", flush=True)
        ce = np.mean(passes, axis=0).astype(np.float32)
        a = float(cands["alpha"])
        hyb = (a * cands["bm25"][:, :args.depth] + (1 - a) * cands["dense"][:, :args.depth]).astype(np.float32)
        return idx, ce, hyb

    def ranked(idx, ce, hyb, w, d=None):
        d = d or idx.shape[1]  # rerank only the top-d hybrid candidates
        s = zscore(ce[:, :d]) + w * zscore(hyb[:, :d])
        return np.take_along_axis(idx[:, :d], np.argsort(-s, axis=1), axis=1)

    gold_val = np.array([pos_of[q["item_id"]] for q in val])

    def recall(top, k):
        return float((top[:, :k] == gold_val[:, None]).any(axis=1).mean())

    # ---- train (skipped with --zero_shot: epochs = 0, the loop below does nothing)
    if args.epochs:
        tr_c = load_cands("train", train)
        tr_idx = tr_c["idx"][:, :args.neg_depth]
        if args.train_limit:  # small runs for comparing settings; same first-N queries every time
            train, tr_idx = train[:args.train_limit], tr_idx[:args.train_limit]
        if args.pseudo:
            # pseudo-labelled val/test queries: negatives come from their own hybrid candidates
            extra = load_pseudo(args.pseudo, val, test)
            te_rows = load_cands("test", test)["idx"]
            rows = {q["query_id"]: va_c["idx"][i, :args.neg_depth] for i, q in enumerate(val)}
            rows.update({q["query_id"]: te_rows[i, :args.neg_depth] for i, q in enumerate(test)})
            if extra:
                tr_idx = np.vstack([tr_idx] + [rows[q["query_id"]][None] for q in extra])
            train = train + extra
            print(f"pseudo labels: +{len(extra):,} training queries from {args.pseudo}")
        gold = np.array([pos_of[q["item_id"]] for q in train])
        qtext = [qtext_of(q) for q in train]
        if use_list:  # the new layer starts from random weights: its own, larger learning rate
            rest = [p for n_, p in model.named_parameters() if not n_.startswith("list.")]
            opt = torch.optim.AdamW([{"params": rest}, {"params": model.list.parameters(), "lr": args.list_lr}],
                                    lr=args.lr, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = math.ceil(len(train) / args.qbs) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        rng = np.random.default_rng(SEED)
        # --neg_dedup J: a candidate whose title shares >= J (Jaccard of word sets) with the gold title is
        # likely the same product in another size/colour, so it is not used as a negative
        if args.neg_dedup:
            ttok = [set(re.findall(r"[a-z0-9]+", (it.get("title") or "").lower())) for it in catalog]

            def not_dup(g, cands):
                keep = [c for c in cands if len(ttok[g] & ttok[c]) < args.neg_dedup * max(1, len(ttok[g] | ttok[c]))]
                return np.array(keep if keep else list(cands), dtype=cands.dtype)

        # training-time augmentation; its own generator, so negatives are drawn exactly as without it
        aug_on = args.train_shuffle or args.drop_review_p > 0
        rng_aug = np.random.default_rng(SEED + 1)

        def augment(q):
            # reviews in a new random order; with prob. drop_review_p one review is left out (>= 2 kept)
            rv = [q["reviews"][j] for j in rng_aug.permutation(len(q["reviews"]))] if args.train_shuffle \
                else list(q["reviews"])
            if len(rv) > 2 and rng_aug.random() < args.drop_review_p:
                rv.pop(int(rng_aug.integers(len(rv))))
            q = dict(q, reviews=rv)
            if args.query_mode == "concat":
                return query_text(q)
            return fit_reviews(q) if args.query_mode == "per_review" else pack_reviews(q)

        print(f"cross-encoder {args.init} train={len(train):,} group={args.group} "
              f"negatives from hybrid top-{args.neg_depth}, {steps} steps")

    def save_ckpt():
        if not args.limit and not args.no_ckpt:
            ckpt = out / "ckpt" / args.name
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt / "model.pt")
            tok.save_pretrained(ckpt)

    # --patience P: val after every epoch (top-min(depths), best w), keep the best epoch, stop after P epochs
    # without a gain. The learning-rate schedule still spans --epochs, so a run stopped at epoch 2 of 4 is
    # not the same as a 2-epoch run.
    best_key, best_ep, best_state, bad = None, -1, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(train))
        t0, run_loss = time.time(), 0.0
        for step, s in enumerate(range(0, len(perm), args.qbs)):
            bi = perm[s:s + args.qbs]
            qs, its, off = [], [], [0]  # off[k]:off[k+1] = pairs of the k-th query (gold first)
            for i in bi:
                qt = augment(train[i]) if aug_on else qtext[i]
                if args.neg_top_k:  # k negatives from hybrid ranks 1..neg_top, the rest from neg_top+1..neg_depth
                    hi, lo = tr_idx[i][:args.neg_top], tr_idx[i][args.neg_top:]
                    hi, lo = hi[hi != gold[i]], lo[lo != gold[i]]
                    if args.neg_dedup:
                        hi, lo = not_dup(gold[i], hi), not_dup(gold[i], lo)
                    k = min(args.neg_top_k, args.group - 1, len(hi))
                    pick = np.concatenate([rng.choice(hi, k, replace=False),
                                           rng.choice(lo, min(args.group - 1 - k, len(lo)), replace=False)])
                else:
                    negs = tr_idx[i][tr_idx[i] != gold[i]]
                    if args.neg_dedup:
                        negs = not_dup(gold[i], negs)
                    pick = rng.choice(negs, min(args.group - 1, len(negs)), replace=False)
                for c in [gold[i], *pick]:
                    qs.append(qt)
                    its.append(itext[c])
                off.append(len(qs))  # fewer than `group` pairs when --neg_dedup leaves few negatives
            opt.zero_grad()
            loss = 0.0
            zero1 = torch.zeros(1, dtype=torch.long, device=device)
            if args.query_mode == "chunks":
                for k in range(len(bi)):  # one query per pass: its items x its chunks
                    ch = qs[off[k]]
                    if len(ch) > args.max_chunks_train:
                        ch = [ch[j] for j in sorted(rng.choice(len(ch), args.max_chunks_train, replace=False))]
                    items = its[off[k]:off[k + 1]]
                    with amp():
                        logits = model(tokenize([c for _ in items for c in ch], [it for it in items for _ in ch]), use_list)
                        if use_list:  # per chunk: the items' vectors attend to each other
                            logits, v = logits
                            v = v.view(len(items), len(ch), -1).transpose(0, 1)
                            logits = logits.view(len(items), len(ch)) + model.list(v).transpose(0, 1)
                    pooled = torch.logsumexp(logits.float().view(len(items), len(ch)), dim=1)
                    part = F.cross_entropy(pooled[None], zero1) / len(bi)
                    part.backward()
                    loss += part.detach()
            for m in range(0, len(bi) if args.query_mode != "chunks" else 0, args.micro_q):  # listwise loss per query, so split by query
                ks = range(m, min(m + args.micro_q, len(bi)))
                a, b = off[m], off[ks[-1] + 1]
                with amp():
                    logits = model(tokenize(qs[a:b], its[a:b])).float()
                part = sum(F.cross_entropy(logits[off[k] - a:off[k + 1] - a][None], zero1) for k in ks) / len(bi)
                part.backward()
                loss += part.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % args.log_every == 0:
                print(f"ep {ep + 1} step {step + 1}/{math.ceil(len(perm) / args.qbs)} "
                      f"loss {run_loss / args.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
        if not args.patience:
            save_ckpt()  # every epoch (a stopped run keeps the last finished epoch)
        if args.patience or (args.eval_every_epoch and ep < args.epochs - 1):
            free_gpu("before val scoring")  # optimizer state is still needed here
            d0, full = min(args.depths), args.depth
            args.depth = d0  # per-epoch check on the shallowest depth only (cheaper)
            idx, ce, hyb = rerank(val, va_c)
            args.depth = full
            print(f"[val] ep {ep + 1} {args.name}  depth {d0}  "
                  f"ce only R@10={recall(ranked(idx, ce, hyb, 0.0, d0), 10):.4f}  "
                  f"ce+hybrid(w=1) R@10={recall(ranked(idx, ce, hyb, 1.0, d0), 10):.4f}", flush=True)
            if args.patience:
                key = max((recall(t, 10), recall(t, 1)) for t in (ranked(idx, ce, hyb, w, d0) for w in args.weights))
                if best_key is None or key > best_key:
                    best_key, best_ep, bad = key, ep, 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    save_ckpt()  # the best epoch so far is on disk too
                    print(f"[val] ep {ep + 1} {args.name}  best w: R@10={key[0]:.4f} R@1={key[1]:.4f}  (best so far)",
                          flush=True)
                else:
                    bad += 1
                    print(f"[val] ep {ep + 1} {args.name}  best w: R@10={key[0]:.4f} R@1={key[1]:.4f}  "
                          f"(no gain {bad}/{args.patience})", flush=True)
                    if bad >= args.patience:
                        break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[val] best epoch {best_ep + 1} {args.name}  R@10={best_key[0]:.4f} (depth {min(args.depths)})",
              flush=True)
        del best_state
    if args.epochs and not args.limit and not args.no_ckpt:
        # training finished: run_final.sh then only re-scores from this checkpoint (--zero_shot --ckpt_in)
        # the hashes tell run_final.sh whether this checkpoint was trained on the current candidates / pseudo labels
        sha1 = lambda f: hashlib.sha1(Path(f).read_bytes()).hexdigest()
        (out / "ckpt" / args.name / "train_done.json").write_text(json.dumps(
            {"epochs": args.epochs, "patience": args.patience, "best_epoch": best_ep + 1 if best_key else args.epochs,
             "cands_sha1": sha1(out / "cands" / f"{args.cands}_train.npz"),
             "pseudo_sha1": sha1(args.pseudo) if args.pseudo else ""}))

    # ---- val: CE alone vs CE + hybrid
    if args.epochs:  # training is over: drop the AdamW state (2 fp32 copies of the weights)
        del opt, sched
    free_gpu("before val scoring")
    t0 = time.time()
    idx, ce, hyb = rerank(val, va_c)
    print(f"val reranked ({time.time() - t0:.0f}s)")
    print(f"[val] hybrid (before rerank)  R@1={recall(idx, 1):.4f}  R@10={recall(idx, 10):.4f}  "
          + "  ".join(f"R@{d}={recall(idx, d):.4f}" for d in sorted(args.depths)))
    res = {}
    for d in sorted(args.depths):
        for w in args.weights:
            top = ranked(idx, ce, hyb, w, d)
            res[(d, w)] = (recall(top, 10), recall(top, 1))  # ties on R@10 go to the better R@1
            print(f"[val] {args.name} depth={d} w={w}  R@1={res[(d, w)][1]:.4f}  R@10={res[(d, w)][0]:.4f}",
                  flush=True)
    bd, best = max(res, key=res.get)
    print(f"chosen depth = {bd}, w = {best} (w=0 is the cross-encoder alone)")
    np.savez_compressed(out / "cands" / f"{args.name}_val_scores.npz", idx=idx[:, :bd], ce=ce[:, :bd],
                        hyb=hyb[:, :bd], w=best, depth=bd)
    if use_list:
        np.save(out / "cands" / f"{args.name}_val_base.npy", base_scores[0][:, :bd])
        np.savez(out / "cands" / f"{args.name}_val_pairs.npz", **base_scores["pairs"])
        torch.save({k: v.cpu() for k, v in model.list.state_dict().items()}, out / "cands" / f"{args.name}_list.pt")
        for w in args.weights:
            top = ranked(idx, base_scores[0], hyb, w, bd)
            print(f"[val] {args.name} WITHOUT the list term depth={bd} w={w}  R@1={recall(top, 1):.4f}  R@10={recall(top, 10):.4f}",
                  flush=True)
    vq = [q["query_id"] for q in val]
    save_predictions(out / f"{args.name}_val_top10.json", vq,
                     item_ids[ranked(idx, ce, hyb, best, bd)[:, :10]].tolist())
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.name}_result.json").write_text(json.dumps(
        {"depth": bd, "w": best, "R@10": res[(bd, best)][0], "R@1": res[(bd, best)][1],
         "ce_only_R@10": res.get((bd, 0.0), (None,))[0],
         "grid": [{"depth": d, "w": w, "R@10": r[0], "R@1": r[1]} for (d, w), r in res.items()]}, indent=2))
    if args.skip_test:
        return

    # ---- test: only the depth chosen on val is scored (deeper candidates were dropped from the saved
    # scores anyway; at depth 100 vs 30 this saves ~3 h on an L4 with review chunks)
    args.depth = bd
    te_c = load_cands("test", test)
    t0 = time.time()
    idx, ce, hyb = rerank(test, te_c, "test")
    print(f"test reranked ({time.time() - t0:.0f}s)")
    np.savez_compressed(out / "cands" / f"{args.name}_test_scores.npz", idx=idx[:, :bd], ce=ce[:, :bd],
                        hyb=hyb[:, :bd], w=best, depth=bd)
    qids = [q["query_id"] for q in test]
    for tag, w in (("", best), ("_only", 0.0)):
        pred = item_ids[ranked(idx, ce, hyb, w, bd)[:, :10]].tolist()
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
    p.add_argument("--query_mode", choices=["concat", "per_review", "chunks"], default="concat")
    p.add_argument("--q_budget", type=int, default=224, help="query tokens (per_review: whole query; chunks: one chunk)")
    p.add_argument("--micro_q", type=int, default=4, help="queries per forward pass (<= --qbs)")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (fits bigger groups)")
    p.add_argument("--tta", type=int, default=1,
                   help="test-time augmentation: score this many review orders and average (1 = off)")
    p.add_argument("--tta_resume", action="store_true",
                   help="skip TTA passes already saved as <out>/cands/<name>_<split>_tta<t>.npy")
    p.add_argument("--train_shuffle", action="store_true",
                   help="training: new random review order for every query each time it is used")
    p.add_argument("--drop_review_p", type=float, default=0.0,
                   help="training: probability of leaving one review out (queries with >= 3 reviews)")
    p.add_argument("--clean_text", action="store_true",
                   help="strip <br />, [[VIDEOID]], URLs, HTML entities; [[ASIN:id name]] -> name (CE input only)")
    p.add_argument("--raw_cls", action="store_true", help="head on the raw [CLS] state instead of the pooler output")
    p.add_argument("--no_ckpt", action="store_true", help="do not save the trained model (quick comparisons)")
    p.add_argument("--max_chunks_train", type=int, default=3, help="chunks per query in a training step")
    p.add_argument("--val_limit", type=int, default=0, help="score only the first N val queries (quick checks)")
    p.add_argument("--train_limit", type=int, default=0, help="train on the first N train queries only")
    p.add_argument("--depths", type=int, nargs="+", default=[30],
                   help="rerank the top-d hybrid candidates; several values are compared on val")
    p.add_argument("--neg_depth", type=int, default=30, help="sample training negatives from this many")
    p.add_argument("--neg_top", type=int, default=10, help="with --neg_top_k: the 'hard' part is ranks 1..neg_top")
    p.add_argument("--neg_top_k", type=int, default=0,
                   help="negatives per query drawn from hybrid ranks 1..neg_top (0 = all uniform from top neg_depth)")
    p.add_argument("--neg_dedup", type=float, default=0.0,
                   help="skip negatives whose title word-set Jaccard with the gold title is >= this (0 = off)")
    p.add_argument("--group", type=int, default=8, help="1 gold + group-1 negatives per query")
    p.add_argument("--qbs", type=int, default=4, help="queries per step (pairs = qbs * group)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--zero_shot", action="store_true", help="no training, score with --init as is")
    p.add_argument("--ckpt_in", default=None, help="model.pt of a cross-encoder trained earlier by this script")
    p.add_argument("--pseudo", default=None, help="JSON of pseudo-labelled val/test queries (self_train.py)")
    p.add_argument("--eval_every_epoch", action="store_true")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: val after every epoch, keep the best, stop after this many without gain (0 = off)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip_test", action="store_true")
    p.add_argument("--list_layers", type=int, default=0,
                   help="self-attention layers over the candidates of a query, on top of the CE (0 = off, plain rerank.py)")
    p.add_argument("--list_lr", type=float, default=1e-4, help="learning rate of the list layers")
    main(p.parse_args())
