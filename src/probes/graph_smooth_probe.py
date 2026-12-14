"""Is there room for a GNN? CPU check with the untrained form of one (score propagation over an item graph).

A GNN layer without learned weights is "replace / mix a node's value with the average over its neighbours" (SGC,
APPNP, label propagation). Here the nodes are the 100 candidates of a query, the value is the ranking score, and the
edges come from what the data offers:
  text kNN     k nearest candidates by TF-IDF cosine of title + store + features (weights = cosine, rows sum to 1)
  same store   candidates of the same store (brand)
  category     only the 20,000 train items have a category, so every other item gets a predicted leaf (TF-IDF + logistic
               classifier on the item text, trained on the train-split items as in src/category_signal.py; 79% right on
               unseen items). Edges: same leaf / same level-3 parent / agreement of the two leaf distributions, alone
               and as a filter or weight on the text edges
There are no other edges: every train item has exactly one query (20,000 different items), so the query-item graph
is a matching, and 30,000 catalog items have no labelled edge at all.
  smooth    s + b A s            (1 hop)      s + b (A s + A A s) / 2     (2 hops)        homophily: neighbours agree
  contrast  s - b A s            a candidate must beat its own neighbourhood (the opposite assumption)
Bases on val (no hubness): hybrid, CE + hybrid, ranking without train items + catalog time prior. b is picked on one
half of val and scored on the other (both ways).

Run from the repo root: python src/probes/graph_smooth_probe.py      (needs outputs/cache/feat26.pkl)
"""
import pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from final_fuse import top10, z
from utils import load_data, train_val_split

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time()
cat, full, test = load_data("data"); tr, va = train_val_split(full)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); nq = len(va)
V = np.load(f"{OUT}/cands/{SC}_val_scores.npz"); iv = V["idx"]; hyb = z(V["hyb"]); mv = z(V["ce"]) + float(V["w"]) * hyb
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); nt = ~mem_tr[iv]; t = 1.2
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))

from sklearn.feature_extraction.text import TfidfVectorizer
txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(txt).astype(np.float32).tocsr()
store = np.array([c.get("store") or "" for c in cat])
C = np.stack([(Y[r] @ Y[r].T).toarray() for r in iv])                 # (nq, 100, 100) cosine between the candidates
C[:, np.arange(100), np.arange(100)] = 0
st = store[iv]; S_ = ((st[:, :, None] == st[:, None, :]) & (st[:, :, None] != "")).astype(np.float32)
S_[:, np.arange(100), np.arange(100)] = 0
# ---- category of every item: true for the train-split items, predicted for the rest
from sklearn.linear_model import SGDClassifier
from utils import item_text
paths = [l.strip() for l in open("data/category_taxonomy.txt", encoding="utf-8") if l.strip()]; cid = {p_: i for i, p_ in enumerate(paths)}
par = np.unique([p_.rsplit(" > ", 1)[0] for p_ in paths], return_inverse=True)[1]          # level-3 parent of every leaf
Xi = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2), max_features=300000, dtype=np.float32).fit_transform([item_text(c) for c in cat])
tp = np.array([pos[q["item_id"]] for q in tr]); ty = np.array([cid[q["category_path"]] for q in tr])
clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, tol=1e-4, random_state=42, n_jobs=-1).fit(Xi[tp], ty)
PI = np.zeros((len(cat), len(paths)), np.float32); PI[:, clf.classes_] = clf.predict_proba(Xi)
vy = np.array([cid[q["category_path"]] for q in va]); acc = float((PI[gv].argmax(1) == vy).mean())
PI[tp] = 0; PI[tp, ty] = 1
leaf = PI.argmax(1)[iv]; eye = np.eye(100, dtype=bool)[None]
L_ = ((leaf[:, :, None] == leaf[:, None, :]) & ~eye).astype(np.float32)
L3 = ((par[leaf][:, :, None] == par[leaf][:, None, :]) & ~eye).astype(np.float32)
PA = np.einsum("qic,qjc->qij", PI[iv], PI[iv]) * ~eye
print(f"item leaf classifier: {acc:.4f} right on the val gold items (never seen); candidates sharing the leaf of a candidate: "
      f"{L_.sum(2).mean():.1f} of 99, the level-3 parent: {L3.sum(2).mean():.1f}", flush=True)
print(f"candidate graphs built ({time.time() - t0:.0f}s): mean cosine to the nearest candidate {C.max(2).mean():.3f}, "
      f"to the 5th {np.sort(C, 2)[:, :, -5].mean():.3f}; candidates with a same-store candidate {(S_.sum(2) > 0).mean():.3f}", flush=True)


def knn(M, k):
    th = np.sort(M, 2)[:, :, -k][:, :, None]
    return np.where(M >= np.maximum(th, 1e-9), M, 0)


def norm(A, mask=None):
    if mask is not None:                                               # edges between the kept candidates only
        A = A * mask[:, :, None] * mask[:, None, :]
    return A / np.maximum(A.sum(2, keepdims=True), 1e-9)


hit = lambda s: (top10(s, iv) == gv[:, None]).any(1)
GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, -0.25, -0.5]


def held(r):
    ev, od = np.arange(nq) % 2 == 0, np.arange(nq) % 2 == 1
    a1, a2 = r[:, ev].mean(1).argmax(), r[:, od].mean(1).argmax()
    return float((r[a1, od].mean() + r[a2, ev].mean()) / 2), GRID[a1], GRID[a2], np.where(ev, r[a2], r[a1]).astype(float)


bases = {"hybrid": (hyb, None), "CE + hybrid": (mv, None), "no train items + catalog prior": (mv + t * lcv, nt)}
graphs = {"text kNN 5": knn(C, 5), "text kNN 20": knn(C, 20), "text kNN 50": knn(C, 50), "text, all": C, "same store": S_,
          "same leaf": L_, "same level 3": L3, "leaf agreement": PA, "text kNN 20 in leaf": knn(C * L_, 20),
          "text x leaf agr. kNN 20": knn(C * PA, 20), "text kNN 20, other leaf": knn(C * (1 - L_), 20)}
rng = np.random.default_rng(42); B = rng.integers(0, nq, (5000, nq))
for bname, (s, mask) in bases.items():
    m = np.ones_like(s, bool) if mask is None else mask
    s0 = np.where(m, s - (s * m).sum(1, keepdims=True) / m.sum(1, keepdims=True), 0.0)   # centred over the kept candidates
    fin = (lambda x: np.where(mask, x, -np.inf)) if mask is not None else (lambda x: x)
    print(f"\n{bname}: base R@10 {hit(fin(s)).mean():.4f}")
    for gname, G in graphs.items():
        A = norm(G, mask)
        p1 = np.einsum("qij,qj->qi", A, s0); p2 = np.einsum("qij,qj->qi", A, p1)
        for hops, prop in (("1 hop", p1), ("2 hops", (p1 + p2) / 2)):   # a node without neighbours gets 0
            r = np.array([hit(fin(s + b * prop)) for b in GRID])
            h = held(r)
            dd = (h[3] - r[0])[B].mean(1) * 100                         # paired bootstrap of held-out minus base
            print(f"  {gname:24s} {hops:6s} | held-out {h[0]:.4f} (b {h[1]}/{h[2]}; {100 * (h[0] - r[0].mean()):+.2f} "
                  f"[{np.percentile(dd, 2.5):+.2f}, {np.percentile(dd, 97.5):+.2f}]) | b = "
                  + "  ".join(f"{b:+.2f}: {v:.4f}" for b, v in zip(GRID[1:], r[1:].mean(1))), flush=True)
print(f"done ({time.time() - t0:.0f}s)")
