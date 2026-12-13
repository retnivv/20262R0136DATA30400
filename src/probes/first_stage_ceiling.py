"""First-stage ceiling (val): how deep is the gold item in the full hybrid ranking, how much does the catalog
time prior move it at stage 1, and how often does a gold item from a deep hybrid rank reach the final top ten?
Uses the local bi-encoder outputs/ckpt/ft_bert_listwise_neg3_ep8 (hybrid R@100 0.938, the same as the c510 model
of the final run, whose checkpoint is not on this machine). GPU, about 8 min on an RTX 4060.
usage (repo root): python src/probes/first_stage_ceiling.py [feature cache of prior_hub_variants.py]"""
import ctypes, os, pickle, sys, time
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, "src")
from bm25 import BM25
from finetune import RETRIEVER_KEYS
from hybrid import retriever_config, zscore
from finetune import Retriever
from final_fuse import inv_softmax, z
from two_case import CatalogTime, Gate, lsm, review_times, two_case
from utils import item_text, load_data, query_text, set_seed, train_val_split

if os.name == "nt":
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003))
set_seed(); t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gv = np.array([pos[q["item_id"]] for q in va])
mem = np.zeros(n, bool); mem[[pos[q["item_id"]] for q in tr]] = True
alpha = float(np.load("outputs/cands/hybrid_bert_val.npz")["alpha"])

bm25 = BM25(3.0, 1.0).fit([item_text(c) for c in cat])
qb = bm25.query_matrix([query_text(q) for q in va], "log")
zb = np.vstack([zscore((qb[s:s + 500] @ bm25.W).toarray()).astype(np.float32) for s in range(0, len(va), 500)])
print(f"bm25 done ({time.time() - t0:.0f}s)", flush=True)
a = SimpleNamespace(ckpt="outputs/ckpt/ft_bert_listwise_neg3_ep8", eval_bs=128, **{k: None for k in RETRIEVER_KEYS})
ret = Retriever(retriever_config(a), "cuda"); ret.qp, ret.pp = "", ""
E = ret.encode_items(cat); Q = ret.encode_queries(va)
E, Q = (x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32) for x in (E, Q))
zd = zscore(Q @ E.T).astype(np.float32)
del ret; torch.cuda.empty_cache()
print(f"dense done ({time.time() - t0:.0f}s), alpha {alpha}", flush=True)
hyb = alpha * zb + (1 - alpha) * zd
ar = np.arange(len(va))
rank = lambda s: (s > s[ar, gv][:, None]).sum(1) + 1
KS = (10, 30, 50, 100, 200, 300, 500, 1000)
show = lambda name, r: print(f"{name:34s}" + "  ".join(f"R@{k} {np.mean(r <= k):.4f}" for k in KS), flush=True)
rb, rd, rh = rank(zb), rank(zd), rank(hyb)
show("bm25", rb); show("dense", rd); show(f"hybrid a={alpha}", rh)

ct = CatalogTime(cat); ct.fit("tr", tr, pos)
pred, l1, l0 = ct.fits["tr"]
d = np.median(review_times(va), 1)[:, None] - pred[None, :]
L = (l1 - l0)[np.clip(((d - ct.ed[0]) / 0.25).astype(int), 0, len(l1) - 1)].astype(np.float32); del d
print("\n== catalog time prior added at stage 1 (score = hybrid + beta * LLR; z-scores have std 1 over the catalog)")
sd = float(hyb.std(1).mean())
for beta in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    show(f"hybrid + {beta} * time prior", rank(hyb + beta * sd * L))
best = rank(hyb + 0.15 * sd * L)
print("\n== where is the gold item when the hybrid top-100 misses it?")
m = rh > 100
print(f"missed {m.sum()} of {len(va)}: hybrid rank 101-200 {np.mean(rh[m] <= 200):.3f}, 201-500 {np.mean((rh[m] > 200) & (rh[m] <= 500)):.3f}, "
      f"501-2000 {np.mean((rh[m] > 500) & (rh[m] <= 2000)):.3f}, beyond {np.mean(rh[m] > 2000):.3f}")
print(f"   of the missed: in BM25 top-100 {np.mean(rb[m] <= 100):.3f}, in dense top-100 {np.mean(rd[m] <= 100):.3f}, "
      f"in top-100 with the time prior (0.15) {np.mean(best[m] <= 100):.3f}")
print(f"   median BM25 rank {np.median(rb[m]):.0f}, median dense rank {np.median(rd[m]):.0f}")
nw = np.array([sum(len(x['text'].split()) for x in q['reviews']) for q in va])
print(f"   words in the five reviews: missed median {np.median(nw[m]):.0f}, others {np.median(nw[~m]):.0f}")
union = (rb <= 100) | (rd <= 100) | (rh <= 100)
print(f"   union of the three top-100 lists: {union.mean():.4f}; union of top-200 lists: {((rb <= 200) | (rd <= 200) | (rh <= 200)).mean():.4f}")

if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    print("\n== how often does a gold item reach the final top ten, by its rank in the candidate list? (m5a setting)")
    OUT = "outputs/aws_results/results_1212_0853/outputs"
    T, V = np.load(f"{OUT}/cands/final_ce_test_scores.npz"), np.load(f"{OUT}/cands/final_ce_val_scores.npz")
    it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
    Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open(sys.argv[1], "rb"))
    gin = iv == gv[:, None]
    t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(mv, ~mem[iv], t)[gin].mean())), 1); rho = 1 - float(gin.any(1).mean())
    kw = dict(t=t, w={"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5}, cat_w=1.0, outside=5, rho=rho)
    sv, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
    gate = Gate(dv, two_case(mt, it, F18, lcat=lct18, **kw)[2], float(Fv["mem"].mean()))
    sv = two_case(mv, iv, Fv, p=gate.posterior(dv, prv), lcat=lcv, **kw)[0]; st = two_case(mt, it, Ft, p=gate.posterior(dt, prt), lcat=lct, **kw)[0]
    hv = inv_softmax(np.vstack([sv, st]), np.vstack([ev, et]), n, 2.0, 0.5)[:len(sv)]
    fin = (np.take_along_axis(ev, np.argsort(-hv, 1)[:, :10], 1) == gv[:, None]).any(1)
    print("   candidate columns are in hybrid order:", bool((np.diff(V["hyb"], axis=1) <= 1e-6).all()))
    hr = np.where(gin.any(1), gin.argmax(1) + 1, 9999)
    for lo, hi in ((1, 10), (11, 30), (31, 50), (51, 75), (76, 100)):
        b = (hr >= lo) & (hr <= hi)
        print(f"   hybrid rank {lo:3d}-{hi:3d}: {b.sum():4d} queries, gold in the final top ten {fin[b].mean():.3f}")
print(f"done ({time.time() - t0:.0f}s)")
