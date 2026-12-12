"""Two-case ranking with the review memory (used by final_fuse.py --rule two_case).

The answer of a test query is either a train item or not (TA 11-15: train items can be test answers). For a train
item we hold its 5 train reviews (the "memory"), so the query's reviews can be compared with them directly; for the
other items there is only the catalog text. One score for both kinds mixes two different amounts of evidence, so the
candidates are split and merged by the probability of being the answer:

  A side (train candidates):  logit_A(X) = [meta(X) + zr_w * ZR(X)] / t + sum_f w_f * LLR_f(X)
  B side (other candidates):  logit_B(X) = meta(X) / t + cat_w * Lcat(X)
  score(X) = log p + log_softmax_A(logit_A)(X)     or     log(1 - p) + log_softmax_B(logit_B)(X)

  meta   = z(CE) + w z(hybrid): the review -> catalog model score (final_fuse.py); t = temperature fitted on val
  ZR     = BM25 of the query reviews against the 5 train reviews of X, z-scored over all train review sets
  LLR_f  = sum over the 5 query reviews of log [ P(value | reviews of X) / P(value | any review) ] for the review field
           f: "time" (timestamp; a product is reviewed in a narrow period: the 5 train reviews of an item span 1.7 years
           (median) while items are spread over 2000-2023) and "help" (helpful_vote), "rate", "ver", "len" (TimeModel,
           FieldModel; all fitted by leave-one-out on the train split, no label of val or test)
  Lcat   = the same idea for items without reviews: the query's median review time against the time a ridge regression
           predicts from the catalog text of X (CatalogTime)
  p      = share of queries whose answer is a train item: a constant, or per query from the gate (below)

Optional parts:
  outside M: the M train items outside the 100 candidates with the best memory evidence join the A side, with the
           prior of an item outside the list (rho / number of such items, rho = 1 - val Recall@100 of the candidates).
  gate:    posterior p_q = prior odds * LR(D_q), D_q = how much the evidence lifts the A side over its prior mass minus
           the same for the B side. LR is estimated without labels: val queries against the train-split memory hold no
           memory query (null), test queries against the same memory hold the catalog share of them (18,000 / 50,000),
           so the density ratio test / val of D (isotonic regression) gives LR. Uses test reviews, never a test label.

Only provided fields are used. Val gold is never a train-split item, so val measures the non-memory side only.
"""
import numpy as np

from bm25 import BM25
from utils import item_text, query_text

YEAR_MS = 365.25 * 24 * 3600 * 1000
S0 = 0.02  # years added to an item's spread before it scales an adaptive bandwidth


def review_times(queries):
    """(n, 5) review times in years"""
    return np.array([[r["timestamp"] for r in q["reviews"]] for q in queries], float) / YEAR_MS + 1970


def em_weights(D, iters=300):
    """mixture weights maximising the mean log of D @ w (D: densities of each point under each component)"""
    w = np.full(D.shape[1], 1 / D.shape[1])
    for _ in range(iters):
        r = D * w
        r /= r.sum(1, keepdims=True)
        w = r.mean(0)
    return w, float(np.log(D @ w).mean())


class TimeModel:
    """Density of one review time given the review times x of the item:
        f_X(t) = sum_k w_k * mean_j Laplace(t - x_j; b_k) + w_bg * g(t),   g = density of all train review times
    kind "single": one bandwidth and background share, both picked by leave-one-out likelihood on the fit items;
    kind "mix": fixed bandwidths and item-adaptive ones (c * (std of x + 0.02 y)), weights by EM on the same
    leave-one-out densities."""

    def __init__(self, t_all, t_fit, kind="single"):
        self.edges = np.arange(1999.0, 2025.01, 0.25)
        h = np.histogram(t_all.ravel(), self.edges)[0].astype(float) + 1.0
        h = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
        self.gdens = h / h.sum() / 0.25
        loo = [(t_fit[:, [i]], np.delete(t_fit, i, 1)) for i in range(5)]
        if kind == "single":
            best = None
            for b in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
                for eps in (0.02, 0.05, 0.1, 0.2, 0.3):
                    self.comps, self.w = [("fix", b)], [1 - eps, eps]
                    ll = np.mean([self.log_f(q, x).mean() for q, x in loo])
                    if best is None or ll > best[0]:
                        best = (ll, b, eps)
            self.ll, b, eps = best
            self.comps, self.w = [("fix", b)], [1 - eps, eps]
        else:
            self.comps = [("fix", b) for b in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)] + [("ada", c) for c in (0.1, 0.3, 1.0, 3.0)]
            D = np.concatenate([np.concatenate([self._comp(q, x)[:, 0], self.g(q)], 1) for q, x in loo])
            self.w, self.ll = em_weights(D)
        self.ll_bg = float(np.log(self.g(t_fit)).mean())

    def g(self, t):
        return self.gdens[np.clip(((t - self.edges[0]) / 0.25).astype(int), 0, len(self.gdens) - 1)]

    def _comp(self, q, x):
        """(..., nq, K): density of each q under each kernel component of the item with times x"""
        d = np.abs(q[..., :, None] - x[..., None, :])
        out = []
        for kind, v in self.comps:
            b = v if kind == "fix" else (v * (x.std(-1, ddof=1) + S0))[..., None, None]
            out.append((np.exp(-d / b) / (2 * b)).mean(-1))
        return np.stack(out, -1)

    def log_f(self, q, x):
        """q (..., nq), x (..., nx) -> (..., nq) log density of each q under the item's times x"""
        d = np.abs(q[..., :, None] - x[..., None, :])
        dens = self.w[-1] * self.g(q)
        for (kind, v), wk in zip(self.comps, self.w[:-1]):
            if wk < 1e-4:
                continue
            b = v if kind == "fix" else (v * (x.std(-1, ddof=1) + S0))[..., None, None]
            dens = wk * (np.exp(-d / b) / (2 * b)).mean(-1) + dens
        return np.log(dens)

    def log_ratio(self, q, x):
        """sum over the query reviews of log f_X(q_i) - log g(q_i)"""
        return (self.log_f(q, x) - np.log(self.g(q))).sum(-1)

    def describe(self):
        comps = " ".join(f"{k}{v}:{w:.3f}" for (k, v), w in zip(self.comps, self.w[:-1]) if w >= 1e-4)
        return f"{comps} background:{self.w[-1]:.3f} | leave-one-out log-lik {self.ll:+.4f} (background only {self.ll_bg:+.4f})"


FIELDS = {  # review field -> (value -> index into the support, support values, kernel bandwidths; 0 = exact value)
    "help": (lambda r: min(int(r["helpful_vote"]), 300), np.log1p(np.arange(301.0)), (0, 0.2, 0.5, 1.0)),
    "rate": (lambda r: int(round(float(r["rating"]))) - 1, np.arange(5.0), (0, 1.0)),
    "ver": (lambda r: int(bool(r["verified_purchase"])), np.arange(2.0), (0,)),
    "len": (lambda r: min(int(np.log1p(len(r["text"])) / 0.1), 99), np.arange(100) * 0.1, (0.1, 0.3, 0.8)),
}


class FieldModel:
    """The same density for a discrete review field: P(value | the item's 5 values) = mixture of kernels around the
    item's values (over the support, each normalised) + the overall distribution; weights by leave-one-out EM."""

    def __init__(self, name, fit_queries):
        self.name = name
        self.fn, V, bws = FIELDS[name]
        M = self.index(fit_queries)
        S = len(V)
        self.g = np.bincount(M.ravel(), minlength=S) + 0.5
        self.g = self.g / self.g.sum()
        self.kerns = []
        for b in bws:
            k = np.exp(-(V[:, None] - V[None, :]) ** 2 / (2 * b * b)) if b > 0 else np.eye(S)
            self.kerns.append(k / k.sum(1, keepdims=True))
        D = []
        for i in range(5):
            oth, q = np.delete(M, i, 1), M[:, i]
            D.append(np.stack([np.mean([k[oth[:, j], q] for j in range(4)], 0) for k in self.kerns] + [self.g[q]], 1))
        self.w, self.ll = em_weights(np.concatenate(D))
        self.ll_bg = float(np.log(self.g[M]).mean())

    def index(self, queries):
        return np.array([[self.fn(r) for r in q["reviews"]] for q in queries])

    def table(self, src):
        """(support size, n items): log P(value | item) - log P(value)"""
        M = self.index(src)
        p = self.w[-1] * self.g[:, None] + sum(wk * np.mean([k[M[:, j]] for j in range(M.shape[1])], 0).T
                                               for k, wk in zip(self.kerns, self.w[:-1]))
        return (np.log(p) - np.log(self.g[:, None])).astype(np.float32)

    def describe(self):
        return f"{self.name}: weights {np.round(self.w, 3).tolist()} | leave-one-out log-lik {self.ll:+.4f} (overall distribution only {self.ll_bg:+.4f})"


def dense_rows(Eq, oq, Em, om, tau=0.05):
    """Set-to-set score of a review bi-encoder: Eq / Em = unit vectors of the review chunks of the queries / the
    memory items, oq / om = the set each chunk belongs to (sorted). For every chunk the soft maximum
    (tau * log-mean-exp of cosine / tau) over the chunks of the other set, averaged over the chunks, both directions
    averaged. rows(s, e) -> (queries s..e, n memory items)."""
    cq, cm = np.bincount(oq), np.bincount(om)
    qs, ms = np.concatenate([[0], np.cumsum(cq)]), np.cumsum(cm) - cm

    def rows(s, e):
        out = []
        for a in range(s, min(e, len(cq)), 500):
            b = min(a + 500, e, len(cq))
            ex = np.exp(Eq[qs[a]:qs[b]] @ Em.T / tau)
            loc = qs[a:b] - qs[a]
            best_m = tau * np.log(np.add.reduceat(ex, ms, axis=1) / cm[None, :])
            best_q = tau * np.log(np.add.reduceat(ex, loc, axis=0) / cq[a:b, None])
            out.append((np.add.reduceat(best_m, loc, axis=0) / cq[a:b, None] + np.add.reduceat(best_q, ms, axis=1) / cm[None, :]) / 2)
        return np.vstack(out)
    return rows


def memory_features(queries, src, idx, pos, n_items, tm, fms, shortlist=0, dense=None):
    """Evidence of every query against the review sets of the items in src (the memory).
    Returns mem (item mask), cand {feature: (nq, n_cand)} at the candidate positions (0 for items without reviews) and,
    with shortlist > 0, the same for the `shortlist` memory items with the best ZR (short_idx, short).
    dense: list of (Eq, oq, Em, om) chunk vectors of review bi-encoders (see dense_rows); feature "zd" = their
    set-to-set score, z-scored over all memory items like ZR, averaged over the encoders."""
    bm = BM25(3.0, 1.0).fit([query_text(q) for q in src])
    qm = bm.query_matrix([query_text(q) for q in queries], "log")
    item = np.array([pos[q["item_id"]] for q in src])
    mem = np.zeros(n_items, bool)
    mem[item] = True
    col = np.zeros(n_items, int)
    col[item] = np.arange(len(item))
    Tq, Tm = review_times(queries), review_times(src)
    fq = {f: m.index(queries) for f, m in fms.items()}
    ftab = {f: m.table(src) for f, m in fms.items()}
    names = ["zr", "time"] + list(fms) + (["zd"] if dense else [])
    drows = [dense_rows(*d) for d in dense or []]
    cand = {k: np.zeros(idx.shape, np.float32) for k in names}
    short = {k: np.zeros((len(queries), shortlist), np.float32) for k in names}
    short_idx = np.zeros((len(queries), shortlist), np.int64)
    for s in range(0, len(queries), 1000):
        e = s + 1000
        m = (qm[s:e] @ bm.W).toarray()
        zr = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
        if dense:
            zd = 0
            for rows in drows:
                m = rows(s, e)
                zd = zd + (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6) / len(drows)

        def at(cols):
            tq = np.repeat(Tq[s:e][:, None, :], cols.shape[1], 1)
            d = {"zr": np.take_along_axis(zr, cols, 1), "time": tm.log_ratio(tq, Tm[cols])}
            for f in fms:
                d[f] = sum(ftab[f][fq[f][s:e, i][:, None], cols] for i in range(5))
            if dense:
                d["zd"] = np.take_along_axis(zd, cols, 1)
            return d

        c = idx[s:e]
        mc = mem[c]
        d = at(col[c])
        for k in names:
            cand[k][s:e] = np.where(mc, d[k], 0)
        if shortlist:
            tk = np.argpartition(-zr, shortlist, 1)[:, :shortlist]
            d = at(tk)
            short_idx[s:e] = item[tk]
            for k in names:
                short[k][s:e] = d[k]
    return {"mem": mem, "cand": cand, "short_idx": short_idx, "short": short}


class CatalogTime:
    """Time prior for items without reviews: ridge regression (TF-IDF of the catalog text) -> median review time of
    the item, fitted on the memory items. llr = log density of (query median time - predicted time) under the
    out-of-fold residuals minus the same under residuals against a random item."""

    def __init__(self, catalog):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.X = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(
            [item_text(c)[:3000] for c in catalog])
        self.ed = np.arange(-26, 26.01, 0.25)
        self.fits = {}

    def fit(self, tag, src, pos):
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import KFold
        it = np.array([pos[q["item_id"]] for q in src])
        y = np.median(review_times(src), 1)
        oof = np.zeros(len(src))
        for a, b in KFold(5, shuffle=True, random_state=42).split(it):
            oof[b] = Ridge(alpha=1.0).fit(self.X[it[a]], y[a]).predict(self.X[it[b]])
        pred = Ridge(alpha=1.0).fit(self.X[it], y).predict(self.X)
        res = y - oof
        self.fits[tag] = (pred, self._logd(res), self._logd(y - np.random.default_rng(0).permutation(oof)))
        return 1 - res.var() / y.var(), res.std()

    def _logd(self, sample):
        h = np.histogram(sample, self.ed)[0] + 0.5
        h = np.convolve(h, [.1, .2, .4, .2, .1], mode="same")
        return np.log(h / h.sum())

    def llr(self, tag, queries, idx):
        pred, l1, l0 = self.fits[tag]
        d = np.median(review_times(queries), 1)[:, None] - pred[idx]
        b = np.clip(((d - self.ed[0]) / 0.25).astype(int), 0, len(l1) - 1)
        return l1[b] - l0[b]


TEXT = ("zr", "zd")  # z-scores on the scale of meta (divided by t with it); the other features are log ratios


def lsm(x, mask, t):
    """log-softmax of x / t over the masked candidates of each row"""
    x = np.where(mask, x / t, -np.inf)
    mx = x.max(1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0)
    return x - mx - np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-30)


def lse(x):
    mx = x.max(1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0)
    return mx + np.log(np.exp(x - mx).sum(1, keepdims=True) + 1e-300)


def two_case(meta, idx, F, t, w, p=0.5, cat_w=0.0, lcat=None, outside=0, rho=0.0):
    """Scores of the two-case rule. w = {"zr" / "zd": weights of the text z-scores (BM25 / bi-encoder),
    "time" / "help" / ...: weights of the LLR features}.
    Returns score (nq, n_cand + outside), the item index of every column, the gate statistic D and the prior mass
    of the A side."""
    mc = F["mem"][idx]
    sA = meta + w.get("zr", 0.0) * F["cand"]["zr"]
    if w.get("zd"):
        sA = sA + w["zd"] * F["cand"]["zd"]
    for f, wf in w.items():
        if f not in TEXT and wf:
            sA = sA + t * wf * F["cand"][f]
    sB = meta + t * cat_w * lcat if cat_w else meta
    lp = meta / t - lse(meta / t)
    m_a = np.exp(lse(np.where(mc, lp, -np.inf)))[:, 0]
    ext, mask_a, mask_b = idx, mc, ~mc
    pa, pb = m_a, 1 - m_a
    if outside:
        E = sum(wf * F["short"][f] / (t if f in TEXT else 1) for f, wf in w.items() if wf)
        E = np.where((F["short_idx"][:, :, None] == idx[:, None, :]).any(2), -np.inf, E)
        o = np.argsort(-E, 1)[:, :outside]
        n_out = F["mem"].sum() - mc.sum(1, keepdims=True)
        s_out = t * (np.log(rho / n_out) + np.take_along_axis(E, o, 1) + lse(meta / t) - np.log(1 - rho))
        ext = np.hstack([idx, np.take_along_axis(F["short_idx"], o, 1)])
        sA, sB = np.hstack([sA, s_out]), np.hstack([sB, np.zeros_like(s_out)])
        mask_a, mask_b = np.hstack([mc, np.isfinite(s_out)]), np.hstack([~mc, np.zeros(s_out.shape, bool)])
        pa, pb = (1 - rho) * m_a + rho * F["mem"].mean(), (1 - rho) * (1 - m_a)
    score = t * np.where(mask_a, np.log(p) + lsm(sA, mask_a, t), np.log(1 - p) + lsm(sB, mask_b, t))
    pa, pb = np.clip(pa, 1e-6, None), np.clip(pb, 1e-6, None)
    D = (lse(np.where(mask_a, sA / t, -np.inf)) - lse(np.where(mask_b, sB / t, -np.inf)))[:, 0] - np.log(pa) + np.log(pb)
    return score, ext, D, pa / (pa + pb)


class Gate:
    """LR(D) = density of D for memory queries / for the other queries, from two unlabelled samples: d_null (no memory
    query) and d_mix (a share pi_mix of memory queries). Isotonic regression of "is from d_mix" on D (the two samples
    weighted equally) gives the density ratio r = mix / null, and mix = pi f1 + (1 - pi) f0 gives LR = (r - (1 - pi)) / pi."""

    def __init__(self, d_null, d_mix, pi_mix):
        from sklearn.isotonic import IsotonicRegression
        x = np.concatenate([d_null, d_mix])
        y = np.concatenate([np.zeros(len(d_null)), np.ones(len(d_mix))])
        sw = np.concatenate([np.full(len(d_null), 1 / len(d_null)), np.full(len(d_mix), 1 / len(d_mix))])
        self.iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(x, y, sample_weight=sw)
        self.pi = pi_mix

    def ratio(self, d):
        r = self.iso.predict(d)
        return r / (1 - r)

    def posterior(self, d, prior):
        lr = np.clip((self.ratio(d) - (1 - self.pi)) / self.pi, 0.02, 50)
        return (prior * lr / (prior * lr + 1 - prior))[:, None]
