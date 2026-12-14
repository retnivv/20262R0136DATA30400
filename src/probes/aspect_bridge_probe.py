"""Aspect-enhanced retrieval (lecture "Search 3": Multi-Aspect Dense Retrieval, KDD'22; TaxoIndex, EMNLP'24), CPU check.

TaxoIndex gives every document core topics (taxonomy nodes) and indicative phrases, trains the retriever to predict
them for any text, and uses the prediction of a query to (a) filter the corpus by topic and (b) enrich the query.
Query labels in training are "the labels of the relevant documents".

What we have of this already: the topic part (src/category_signal.py, F5): predicted leaf category adds 0.0, the TRUE
leaf category adds +1.25 to the hybrid and +0.3 to the final R@10.
This probe is the phrase part, in its simplest label-transfer form, without training a network:
  item phrases     = TF-IDF 1-2 grams of title + store + features (the catalog-side vocabulary, defined for all 50k items)
  predicted phrases of a query = weighted sum of the phrase vectors of the gold items of its nearest train queries
                     (neighbours by review-to-review BM25 z-score, optionally + the review bi-encoder score; these
                     are the shortlists already stored in the feature cache)
  aspect score     = cosine-like dot product of the predicted phrase vector with the phrase vector of a candidate
Val queries are scored against the 18,000 train-split pairs, so no val gold item is among the neighbours' items.
"self" = a candidate that is itself one of the neighbours' gold items gets its own vector back (identity, the memory
case); "no self" removes that term, leaving only "items similar to the items of similar queries".

Run from the repo root: python src/probes/aspect_bridge_probe.py      (needs outputs/cache/feat26.pkl)
"""
import pickle, sys, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, "src")
from final_fuse import top10, z
from two_case import lsm
from utils import load_data, train_val_split

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
V = np.load(f"{OUT}/cands/{SC}_val_scores.npz"); iv = V["idx"]; hyb = z(V["hyb"]); mv = z(V["ce"]) + float(V["w"]) * hyb
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]; t = 1.2
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))

from sklearn.feature_extraction.text import TfidfVectorizer
txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(txt).astype(np.float32).tocsr()
print(f"item phrase vectors {Y.shape}, {Y.nnz / Y.shape[0]:.0f} terms per item ({time.time() - t0:.0f}s)", flush=True)
sidx = Fv["short_idx"]; nq = len(va)
print(f"neighbour shortlist {sidx.shape}; zr of neighbour 1 / 10 / 100: {np.sort(-Fv['short']['zr'], 1)[:, [0, 9, 99]].mean(0).round(2) * -1}", flush=True)


def aspect(sim, k, T, self_term):
    """(nq, n) aspect score of every item, from the k best neighbours under `sim` with weights softmax(sim / T)"""
    o = np.argsort(-sim, 1)[:, :k]; s = np.take_along_axis(sim, o, 1); it = np.take_along_axis(sidx, o, 1)
    w = np.exp((s - s.max(1, keepdims=True)) / T); w /= w.sum(1, keepdims=True)
    W = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(nq), k), it.ravel())), shape=(nq, n), dtype=np.float32)
    S = np.vstack([(W[a:a + 250] @ Y @ Y.T).toarray() for a in range(0, nq, 250)])
    if not self_term:
        S[np.repeat(np.arange(nq), k), it.ravel()] -= w.ravel()   # rows of Y have unit norm
    return S


rank_full = lambda S, mask=None: (np.where(mask, S, -np.inf) if mask is not None else S)
def recall(S, ks=(10, 100), mask=None):
    S = S if mask is None else np.where(mask[None, :], S, -np.inf)
    r = (S > S[np.arange(nq), gv][:, None]).sum(1)
    return [float((r < k).mean()) for k in ks]


def held(make, grid):
    """R@10 of make(a): a picked on one half of val, scored on the other, both ways"""
    r = np.array([make(a) for a in grid])                      # (grid, nq) hits
    ev, od = np.arange(nq) % 2 == 0, np.arange(nq) % 2 == 1
    a1, a2 = r[:, ev].mean(1).argmax(), r[:, od].mean(1).argmax()
    return float((r[a1, od].mean() + r[a2, ev].mean()) / 2), grid[a1], grid[a2], float(r[0].mean()), float(r.mean(1).max())


hit = lambda s, ext=iv: (top10(s, ext) == gv[:, None]).any(1)
nt = ~mem_tr[iv]
print("\nbaselines on val: hybrid top-100 R@10 %.4f | CE + hybrid %.4f | train items removed + catalog time prior %.4f" % (
    hit(hyb).mean(), hit(mv).mean(), hit(np.where(nt, mv + t * lcv, -np.inf)).mean()))
grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
sims = {"BM25 review-to-review": Fv["short"]["zr"], "BM25 + review bi-encoder": Fv["short"]["zr"] + Fv["short"]["zd"]}
for name, sim in sims.items():
    for k, T in ((5, 1.0), (20, 1.0), (20, 3.0), (100, 3.0)):
        for self_term in (True, False):
            S = aspect(sim, k, T, self_term)
            alone = recall(S); alone_nt = recall(S, mask=~mem_tr)
            A = z(np.take_along_axis(S, iv, 1))
            new = float(((S > S[np.arange(nq), gv][:, None]).sum(1) < 100)[~gin.any(1)].mean())
            h1 = held(lambda a: hit(hyb + a * A), grid)
            h2 = held(lambda a: hit(mv + a * A), grid)
            h3 = held(lambda a: hit(np.where(nt, mv + t * lcv + a * A, -np.inf)), grid)
            print(f"{name:26s} k {k:3d} T {T} {'self   ' if self_term else 'no self'} | alone R@10 {alone[0]:.4f} R@100 {alone[1]:.4f} (non-train items only {alone_nt[0]:.4f} / {alone_nt[1]:.4f}) "
                  f"| gold in its top-100 among the {int((~gin.any(1)).sum())} queries the hybrid misses: {new:.3f} "
                  f"| held-out R@10: hybrid + a {h1[0]:.4f} (a {h1[1]}/{h1[2]}, best in-sample {h1[4]:.4f}) "
                  f"| CE + hybrid + a {h2[0]:.4f} (a {h2[1]}/{h2[2]}, best {h2[4]:.4f}) | no-train + a {h3[0]:.4f} (a {h3[1]}/{h3[2]}, best {h3[4]:.4f})", flush=True)
print(f"done ({time.time() - t0:.0f}s)")
