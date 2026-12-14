"""Domain-adaptive pretraining of bert-base-uncased on the provided text only (run_final.sh, step "dapt").

Why: bert-base-uncased has seen books and Wikipedia, not product pages or reviews. Continuing its own pretraining
task on the task's text before fine-tuning is the usual remedy (Gururangan et al. 2020, "Don't Stop Pretraining").

Two losses, as in BERT's pretraining (masked language modelling + a sentence-pair task), on pairs built without any
query -> item label:
  catalog item:  A = title + store, B = features + description of the same item (label 0) or of another item (1)
  review set:    A = one review,    B = another review of the same set (label 0) or a review of another set (1)
Review sets are the train queries (val split included, as text only) and the test queries; the project description
allows the test reviews in training. The pair task keeps the [CLS] pooler trained, which the cross-encoder head
reads (backbones without a pair task did not start learning in our recipe, F23 / F48).

Output: a BertModel directory (encoder + pooler + tokenizer) that rerank.py / finetune.py take as --init.

  python src/dapt_pretrain.py --out outputs/ckpt/dapt_bert --epochs 1      (RTX 4060 Laptop: 41 min)
"""
import argparse
import math
import time

import numpy as np
import torch

from utils import load_data, set_seed


def build_pairs(catalog, queries, rng, pairs_per_set):
    """list of (a, b, label); label 1 = b comes from another item / review set"""
    ex = []
    body = [" ".join(c[f] for f in ("features", "description") if c.get(f)) for c in catalog]
    has = np.array([i for i, b in enumerate(body) if b.strip()])
    for i in has:
        c = catalog[i]
        a = " ".join(c[f] for f in ("title", "store") if c.get(f))
        if rng.random() < 0.5:
            ex.append((a, body[i], 0))
        else:
            j = has[rng.integers(len(has))]
            ex.append((a, body[j], int(j != i)))
    texts = [[r["text"] for r in q["reviews"]] for q in queries]
    for qi, rv in enumerate(texts):
        for _ in range(pairs_per_set):
            a, b = rng.choice(len(rv), 2, replace=False)
            if rng.random() < 0.5:
                ex.append((rv[a], rv[b], 0))
            else:
                qj = int(rng.integers(len(texts)))
                ex.append((rv[a], texts[qj][rng.integers(len(texts[qj]))], int(qj != qi)))
    order = rng.permutation(len(ex))
    return [ex[i] for i in order]


def mask_tokens(ids, special, tok, gen, p=0.15):
    """BERT masking: 15% of the non-special tokens; 80% [MASK], 10% random token, 10% unchanged"""
    labels = ids.clone()
    pick = (torch.rand(ids.shape, generator=gen) < p) & ~special
    labels[~pick] = -100
    r = torch.rand(ids.shape, generator=gen)
    ids = ids.clone()
    ids[pick & (r < 0.8)] = tok.mask_token_id
    rnd = pick & (r >= 0.8) & (r < 0.9)
    ids[rnd] = torch.randint(999, tok.vocab_size, ids.shape, generator=gen)[rnd]
    return ids, labels


def main(args):
    from transformers import AutoTokenizer, BertForPreTraining, get_linear_schedule_with_warmup
    set_seed(42)
    rng = np.random.default_rng(42)
    gen = torch.Generator().manual_seed(42)
    catalog, train, test = load_data(args.data_dir)
    tok = AutoTokenizer.from_pretrained(args.init)
    model = BertForPreTraining.from_pretrained(args.init).float().cuda()
    epochs = [build_pairs(catalog, train + test, rng, args.pairs_per_set) for _ in range(args.epochs)]
    n_steps = sum(len(e) // args.bs for e in epochs)
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
    print(f"{len(epochs[0])} pairs per epoch ({len(catalog)} catalog items, {len(train) + len(test)} review sets x {args.pairs_per_set}), "
          f"{args.epochs} epoch(s), {n_steps} steps of {args.bs}, max_len {args.max_len}, lr {args.lr}", flush=True)
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    plain = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * n_steps), n_steps)
    model.train()
    step, t0, agg = 0, time.time(), np.zeros(4)
    for ex in epochs:
        for s in range(0, len(ex) - args.bs + 1, args.bs):
            if step >= n_steps:
                break
            a, b, y = zip(*ex[s:s + args.bs])
            enc = tok(list(a), list(b), truncation="longest_first", max_length=args.max_len, padding=True,
                      return_special_tokens_mask=True, return_tensors="pt")
            ids, labels = mask_tokens(enc["input_ids"], enc["special_tokens_mask"].bool(), tok, gen)
            y = torch.tensor(y).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids.cuda(), attention_mask=enc["attention_mask"].cuda(), token_type_ids=enc["token_type_ids"].cuda())
            labels = labels.cuda()
            mlm = torch.nn.functional.cross_entropy(out.prediction_logits.float().view(-1, tok.vocab_size), labels.view(-1), ignore_index=-100)
            nsp = torch.nn.functional.cross_entropy(out.seq_relationship_logits.float(), y)
            loss = mlm + nsp
            if not math.isfinite(loss.item()):
                raise SystemExit(f"step {step}: loss is not finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            agg += [mlm.item(), nsp.item(), (out.seq_relationship_logits.argmax(1) == y).float().mean().item(), 1]
            if step % args.log_every == 0 or step == n_steps:
                el = time.time() - t0
                print(f"step {step}/{n_steps}  mlm {agg[0] / agg[3]:.3f}  pair {agg[1] / agg[3]:.3f}  pair acc {agg[2] / agg[3]:.3f}  "
                      f"{el / step:.2f} s/step, {el / 60:.1f} min, about {(n_steps - step) * el / step / 60:.0f} min left", flush=True)
                agg[:] = 0
    if args.out:
        model.bert.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"saved the encoder + pooler to {args.out} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--init", default="bert-base-uncased")
    p.add_argument("--out", default="")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--pairs_per_set", type=int, default=2)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--log_every", type=int, default=100)
    main(p.parse_args())
