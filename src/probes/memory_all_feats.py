# Memory features over ALL train review sets (not only the 100 candidates). CPU. Run from the repo root: python check17a.py DST
# For val (memory = 18k train-split items), test (18k) and test (20k): for each query the 300 memory items with the best
# 0.5 * ZR + 0.5 * time LLR, and the features [ZR, time single, time mixture, helpful, rating, verified, length] there
# and at the 100 candidate positions of the teacher score file.
import sys, time, numpy as np, torch
sys.path.insert(0, "src")
from bm25 import BM25
from utils import load_data, query_text, train_val_split
DST = sys.argv[1]; torch.set_num_threads(8); K = 300
cat, full, test = load_data("data"); tr, va = train_val_split(full); N = len(cat)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
Y = 365.25 * 24 * 3600 * 1000
ts = lambda qs: np.array([[r["timestamp"] for r in q["reviews"]] for q in qs], float) / Y + 1970
edges = np.arange(1999.0, 2025.01, 0.25); h = np.histogram(ts(full).ravel(), edges)[0].astype(float) + 1.0
h = np.convolve(h, [0.25, 0.5, 0.25], mode="same"); gdens = h / h.sum() / 0.25
g = lambda t: gdens[np.clip(((t - edges[0]) / 0.25).astype(int), 0, len(gdens) - 1)]
S0 = 0.02; scale = lambda x: x.std(1, ddof=1) + S0
def comp_dens(q, x, comps):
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
MIX = [("fix", b) for b in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)] + [("ada", c) for c in (0.1, 0.3, 1.0, 3.0)]
T_tr = ts(tr)
w_mix, ll = em(np.concatenate([np.concatenate([comp_dens(T_tr[:, i], np.delete(T_tr, i, 1), MIX), g(T_tr[:, i])[:, None]], 1) for i in range(5)]))
print(f"time mixture weights (leave-one-out, train split): log-lik {ll:+.4f}", np.round(w_mix, 3))
GRID0, DG = 1999.0, 0.005; GRID = np.arange(GRID0, 2025.0, DG) + DG / 2
def table(Tm, comps, w):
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
tbin = lambda qs: np.clip(((ts(qs) - GRID0) / DG).astype(int), 0, len(GRID) - 1)
# discrete fields: kernel mixture over the support, weights by leave-one-out EM
FIELDS = {"help": (lambda r: min(int(r["helpful_vote"]), 300), np.log1p(np.arange(301.0)), (0, 0.2, 0.5, 1.0)),
          "rate": (lambda r: int(round(float(r["rating"]))) - 1, np.arange(5.0), (0, 1.0)),
          "ver": (lambda r: int(bool(r["verified_purchase"])), np.arange(2.0), (0,)),
          "len": (lambda r: min(int(np.log1p(len(r["text"])) / 0.1), 99), np.arange(100) * 0.1, (0.1, 0.3, 0.8))}
fidx = lambda qs, f: np.array([[FIELDS[f][0](r) for r in q["reviews"]] for q in qs])
FIT = {}
for f, (_, V, bws) in FIELDS.items():
    M = fidx(tr, f); S = len(V); gf = np.bincount(M.ravel(), minlength=S) + 0.5; gf = gf / gf.sum(); kerns = []
    for b in bws:
        k = np.exp(-(V[:, None] - V[None, :]) ** 2 / (2 * b * b)) if b > 0 else np.eye(S); kerns.append(k / k.sum(1, keepdims=True))
    D = []
    for i in range(5):
        oth, q = np.delete(M, i, 1), M[:, i]
        D.append(np.stack([np.mean([k[oth[:, j], q] for j in range(4)], 0) for k in kerns] + [gf[q]], 1))
    w, ll = em(np.concatenate(D)); FIT[f] = (kerns, gf, w)
    print(f"{f}: leave-one-out log-lik {ll:+.4f} vs background {np.log(gf[M]).mean():+.4f} | weights", np.round(w, 3))
def disc_table(M, f):
    kerns, gf, w = FIT[f]
    p = w[-1] * gf[:, None] + sum(wk * np.mean([k[M[:, j]] for j in range(M.shape[1])], 0).T for k, wk in zip(kerns, w[:-1]))
    return (np.log(p) - np.log(gf[:, None])).astype(np.float32)
V_ = np.load("outputs/cands/final_teacher_val_scores.npz"); T_ = np.load("outputs/cands/final_teacher_test_scores.npz")
NAMES = ["zr", "t0", "t1", "help", "rate", "ver", "len"]
def build(tag, queries, src, idx):
    t0 = time.time(); item = np.array([pos[q["item_id"]] for q in src]); mem = np.zeros(N, bool); mem[item] = True
    col = np.zeros(N, int); col[item] = np.arange(len(item))
    bm = BM25(3.0, 1.0).fit([query_text(q) for q in src]); qm = bm.query_matrix([query_text(q) for q in queries], "log")
    Tm = ts(src); tabs = [table(Tm, [("fix", 0.35)], [0.9, 0.1]), table(Tm, MIX, w_mix)] + [disc_table(fidx(src, f), f) for f in FIELDS]
    qb = [tbin(queries), tbin(queries)] + [fidx(queries, f) for f in FIELDS]
    nq = len(queries); top = np.zeros((nq, K), np.int32); ft = np.zeros((nq, K, 7), np.float32); fc = np.zeros((nq, idx.shape[1], 7), np.float32)
    for s in range(0, nq, 500):
        e = min(s + 500, nq); m = (qm[s:e] @ bm.W).toarray(); F = [((m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)).astype(np.float32)]
        for tab, b in zip(tabs, qb): F.append(sum(tab[b[s:e, i]] for i in range(5)))
        J = 0.5 * F[0] + 0.5 * F[2]; tk = np.argpartition(-J, K, 1)[:, :K]; c = idx[s:e]; mc = mem[c]
        top[s:e] = item[tk]
        for k, x in enumerate(F):
            ft[s:e, :, k] = np.take_along_axis(x, tk, 1); fc[s:e, :, k] = np.where(mc, np.take_along_axis(x, col[c], 1), 0)
    np.savez(f"{DST}/mem_{tag}.npz", top=top, ft=ft, fc=fc, mem=mem, names=NAMES)
    print(f"{tag}: done ({time.time() - t0:.0f}s)", flush=True)
build("val18", va, tr, V_["idx"]); build("test18", test, tr, T_["idx"]); build("test20", test, full, T_["idx"])
