"""Reads the pilots of src/probes/bi_e5_local.sh: the bi-encoder started from intfloat/e5-base (v1) against the one
started from bert-base-uncased, both in the budget of bi_chunks_c510 (4,000 train queries, 3 epochs), on the full
ranking of the 50,000 items for the 2,000 val queries.
  dense alone; hybrid a z(bm25) + (1 - a) z(dense) as hybrid.py builds the candidates (a = 0.3 is the pipeline's);
  the two dense models together: a z(bm25) + (1 - a) z(b z(e5) + (1 - b) z(bert)).
Recall at 10 / 30 / 100 (100 = the candidate list of the final pipeline, 30 = the depth of the CE pilots).
Paired bootstrap, 5,000 resamples, seed 42. Also: overlap of the misses, and the gain by query length.
usage (repo root): python src/probes/bi_e5_compare.py [e5_name [bert_name]]   (default bi_e5v1_c510 bi_bert_c510_sc)
"""
import sys
import numpy as np
sys.path.insert(0, "src")
from bm25 import BM25
from utils import item_text, load_data, query_text, train_val_split

C = "outputs/bi/cache"
ne, nb = (sys.argv[1:] + ["bi_e5v1_c510", "bi_bert_c510_sc"][len(sys.argv) - 1:])[:2]
cat, full, _ = load_data("data"); _, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gold = np.array([pos[q["item_id"]] for q in val]); nq = len(val)
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
bm = BM25(3.0, 1.0).fit([item_text(it) for it in cat])
ZB = z((bm.query_matrix([query_text(q) for q in val], "log") @ bm.W).toarray().astype(np.float32))
ZE, ZD = z(np.load(f"{C}/{ne}_val_dense.npy")), z(np.load(f"{C}/{nb}_val_dense.npy"))
assert ZE.shape == ZD.shape == ZB.shape == (nq, len(cat))
KS = (10, 30, 100)


def rank(s):  # rank of the gold item (0 = first); ties counted against the gold item
    g = s[np.arange(nq), gold]
    return (s >= g[:, None]).sum(1) - 1


B = np.random.default_rng(42).integers(0, nq, (5000, nq))


def ci(x, y):
    d = y.astype(float) - x.astype(float); bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


def line(name, r):
    print(f"  {name:44s} " + "  ".join(f"R@{k}={np.mean(r < k):.4f}" for k in KS) + f"  R@1={np.mean(r < 1):.4f}")


R = {}
print(f"val n={nq}, {len(cat):,} items. e5 = {ne}, bert = {nb}")
print("dense alone:")
R["e5"], R["bert"] = rank(ZE), rank(ZD)
line("bert", R["bert"]); line("e5", R["e5"])
for b in (0.25, 0.5, 0.75):
    R[f"e5+bert b={b}"] = rank(b * ZE + (1 - b) * ZD); line(f"{b} z(e5) + {1 - b} z(bert)", R[f"e5+bert b={b}"])
print("hybrid a z(bm25) + (1 - a) z(dense):")
R["bm25"] = rank(ZB); line("bm25 alone", R["bm25"])
AS = (0.2, 0.3, 0.4, 0.5)
for a in AS:
    R[f"hb{a}"], R[f"he{a}"] = rank(a * ZB + (1 - a) * ZD), rank(a * ZB + (1 - a) * ZE)
    line(f"bm25 + bert, a={a}", R[f"hb{a}"]); line(f"bm25 + e5,   a={a}", R[f"he{a}"])
print("three signals: a z(bm25) + (1 - a) z(b z(e5) + (1 - b) z(bert)):")
for a in (0.2, 0.3, 0.4):
    for b in (0.25, 0.5, 0.75):
        R[f"h3 a{a} b{b}"] = rank(a * ZB + (1 - a) * z(b * ZE + (1 - b) * ZD)); line(f"a={a}, b={b}", R[f"h3 a{a} b{b}"])
print("differences, points [95% interval]:")
best = lambda p, k: max((n for n in R if n.startswith(p)), key=lambda n: np.mean(R[n] < k))
for k in KS:
    print(f"  R@{k}: dense e5 - bert {ci(R['bert'] < k, R['e5'] < k)} | hybrid a=0.3 e5 - bert {ci(R['hb0.3'] < k, R['he0.3'] < k)}"
          f" | three signals (a=0.3, b=0.5) - bm25 + bert (a=0.3) {ci(R['hb0.3'] < k, R['h3 a0.3 b0.5'] < k)}")
    nb_, ne_, n3 = best("hb", k), best("he", k), best("h3", k)
    print(f"        best setting each (chosen on this val): bm25 + bert [{nb_}] {np.mean(R[nb_] < k):.4f}, bm25 + e5 [{ne_}] {np.mean(R[ne_] < k):.4f}"
          f" {ci(R[nb_] < k, R[ne_] < k)}, three [{n3}] {np.mean(R[n3] < k):.4f} {ci(R[nb_] < k, R[n3] < k)}")
print("misses at 100 (hybrid a=0.3): do the two models miss the same queries?")
mb, me = R["hb0.3"] >= 100, R["he0.3"] >= 100
print(f"  bm25 + bert misses {mb.sum()}, bm25 + e5 misses {me.sum()}, both {np.sum(mb & me)}, only bert {np.sum(mb & ~me)}, only e5 {np.sum(me & ~mb)},"
      f" three signals (a=0.3, b=0.5) misses {np.sum(R['h3 a0.3 b0.5'] >= 100)}")
print("by query length (words in the 5 reviews), hybrid a=0.3 R@100 / R@10:")
nw = np.array([len(query_text(q).split()) for q in val]); edges = np.quantile(nw, [0, 1 / 3, 2 / 3, 1])
for i in range(3):
    m = (nw >= edges[i]) & ((nw < edges[i + 1]) | (i == 2))
    print(f"  {int(edges[i])}-{int(edges[i + 1])} words (n={m.sum()}): bert {np.mean(R['hb0.3'][m] < 100):.4f} / {np.mean(R['hb0.3'][m] < 10):.4f},"
          f" e5 {np.mean(R['he0.3'][m] < 100):.4f} / {np.mean(R['he0.3'][m] < 10):.4f}, three {np.mean(R['h3 a0.3 b0.5'][m] < 100):.4f} / {np.mean(R['h3 a0.3 b0.5'][m] < 10):.4f}")
