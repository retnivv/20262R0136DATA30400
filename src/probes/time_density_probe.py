# Time density refinements (CPU). Run from the repo root.
#  A. leave-one-out log-likelihood of one review time given the other 4 of the item: single Laplace (current) vs
#     EM-weighted mixtures of fixed / item-adaptive bandwidths
#  B. time-only retrieval on a 2 + 3 split of train-split items (rank of the own item among 18,000)
#  C. other review fields (rating, verified_purchase, helpful_vote): same item vs other item of the category
#  D. catalog text -> review time (ridge on TF-IDF): could non-train items get a time prior?
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from utils import load_data, train_val_split, item_text
torch.set_num_threads(8)
cat, full, test = load_data("data"); tr, va = train_val_split(full)
Y = 365.25 * 24 * 3600 * 1000
ts = lambda qs: np.array([[r["timestamp"] for r in q["reviews"]] for q in qs], float) / Y + 1970
T_full, T_tr, T_va, T_te = ts(full), ts(tr), ts(va), ts(test)
edges = np.arange(1999.0, 2025.01, 0.25); h = np.histogram(T_full.ravel(), edges)[0].astype(float) + 1.0
h = np.convolve(h, [0.25, 0.5, 0.25], mode="same"); gdens = h / h.sum() / 0.25
g = lambda t: gdens[np.clip(((t - edges[0]) / 0.25).astype(int), 0, len(gdens) - 1)]
S0 = 0.02
def scale(x): return x.std(1, ddof=1) + S0
def comp_dens(q, x, comps):  # q (n,), x (n,k) -> (n, K) density of q under each component
    out = []
    for kind, v in comps:
        b = np.full(len(x), v) if kind == "fix" else v * scale(x)
        out.append((np.exp(-np.abs(q[:, None] - x) / b[:, None]) / (2 * b[:, None])).mean(1))
    return np.stack(out, 1)
def em(D, it=300):
    w = np.full(D.shape[1], 1 / D.shape[1])
    for _ in range(it):
        r = D * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
    return w, float(np.log(D @ w).mean())
FIX = [("fix", b) for b in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
ADA = [("ada", c) for c in (0.1, 0.3, 1.0, 3.0)]
print("A. leave-one-out on the train split (one review time given the other 4)")
res = {}
for name, comps in (("single b=0.35 eps=0.1", [("fix", 0.35)]), ("fixed mixture", FIX), ("adaptive mixture", ADA), ("fixed + adaptive", FIX + ADA)):
    D = np.concatenate([np.concatenate([comp_dens(T_tr[:, i], np.delete(T_tr, i, 1), comps), g(T_tr[:, i])[:, None]], 1) for i in range(5)])
    if name.startswith("single"): w = np.array([0.9, 0.1]); ll = float(np.log(D @ w).mean())
    else: w, ll = em(D)
    res[name] = (comps, w)
    print(f"  {name:24s} mean log-lik {ll:+.4f} | weights " + " ".join(f"{k[0]}{k[1]}:{x:.3f}" for k, x in zip(comps + [("bg", "")], w)))
print(f"  background only          mean log-lik {np.log(g(T_tr)).mean():+.4f}")
# same with 3 memory points (for the 2 + 3 retrieval below the weights are refitted on 2-point memories? no: reuse)
GRID0, DG = 1999.0, 0.005; GRID = np.arange(GRID0, 2025.0, DG) + DG / 2
def table(Tm, comps, w):  # (G, n) float32: log f_X(t) - log g(t) on the grid
    n = len(Tm); out = np.empty((len(GRID), n), np.float32); s = scale(Tm)
    gt = torch.tensor(GRID, dtype=torch.float32)[:, None, None]; gg = torch.tensor(g(GRID), dtype=torch.float32)[:, None]
    for a in range(0, n, 500):
        x = torch.tensor(Tm[a:a + 500], dtype=torch.float32)[None]; ad = (gt - x).abs()
        dens = (float(w[-1]) * gg).expand(-1, x.shape[1]).clone()
        for (kind, v), wk in zip(comps, w[:-1]):
            if wk < 1e-4: continue
            b = torch.full((1, x.shape[1], 1), float(v)) if kind == "fix" else torch.tensor(v * s[a:a + 500], dtype=torch.float32)[None, :, None]
            dens += float(wk) * (torch.exp(-ad / b) / (2 * b)).mean(-1)
        out[:, a:a + 500] = (torch.log(dens) - torch.log(gg)).numpy()
    return out
bins = lambda t: np.clip(((t - GRID0) / DG).astype(int), 0, len(GRID) - 1)
print("\nB. time-only retrieval, train-split items, memory = 3 reviews, query = the other 2 (2,000 queries, 18,000 items)")
rng = np.random.default_rng(0); P = np.array([rng.permutation(5) for _ in tr]); Tp = np.take_along_axis(T_tr, P, 1)
qi = rng.choice(len(tr), 2000, replace=False)
for name, (comps, w) in res.items():
    t0 = time.time(); L = table(Tp[:, 2:], comps, w); B = bins(Tp[qi][:, :2])
    rk = np.array([(L[B[k]].sum(0) > L[B[k], qi[k]].sum()).sum() + 1 for k in range(len(qi))])
    print(f"  {name:24s} R@1 {np.mean(rk <= 1):.4f} R@10 {np.mean(rk <= 10):.4f} R@100 {np.mean(rk <= 100):.4f} R@1000 {np.mean(rk <= 1000):.4f} median rank {np.median(rk):.0f} ({time.time() - t0:.0f}s)", flush=True)
del L
print("\nC. other fields, 2 + 3 split: same item vs another item of the same category (AUC of -|difference|)")
ck = np.array([q["category_path"] for q in tr]); neg = np.empty(len(tr), int)
for k in np.unique(ck):
    m = np.where(ck == k)[0]; neg[m] = np.roll(rng.permutation(m), 1) if len(m) > 1 else rng.integers(0, len(tr), len(m))
def auc(p, n):
    a = np.concatenate([p, n]); r = a.argsort().argsort() + 1
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
fld = lambda f, fn=float: np.take_along_axis(np.array([[fn(r[f]) for r in q["reviews"]] for q in tr], float), P, 1)
for nm, X in (("rating mean", fld("rating")), ("verified share", fld("verified_purchase")), ("log1p helpful mean", np.log1p(fld("helpful_vote"))),
              ("review length (log chars) mean", np.log1p(fld("text", len)))):
    a, b = X[:, :2].mean(1), X[:, 2:].mean(1)
    print(f"  {nm:32s} AUC {auc(-np.abs(a - b), -np.abs(a - b[neg])):.3f} | overall mean {X.mean():.3f}, item-mean std {X.mean(1).std():.3f}, within-item std {X.std(1).mean():.3f}")
print("\nD. catalog text -> median review time of the item (ridge on TF-IDF; fit on train-split items, test on val items)")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
pos = {c["item_id"]: i for i, c in enumerate(cat)}
txt = lambda qs: [item_text(cat[pos[q["item_id"]]], ["title", "store", "features", "description"])[:3000] for q in qs]
vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=400000)
Xtr = vec.fit_transform(txt(tr)); Xva = vec.transform(txt(va)); ytr, yva = np.median(T_tr, 1), np.median(T_va, 1)
for al in (0.3, 1.0, 3.0):
    pr = Ridge(alpha=al).fit(Xtr, ytr).predict(Xva)
    print(f"  alpha {al}: R2 {1 - ((yva - pr) ** 2).mean() / yva.var():.3f} | residual std {np.std(yva - pr):.2f} y (marginal std {yva.std():.2f} y), mean |error| {np.abs(yva - pr).mean():.2f} y")
