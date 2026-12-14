"""A trained GNN over the candidate graph, cross-fitted on val (user question after graph_final_probe.py: the
parameter-free propagation gained on val but not on Kaggle; can a GNN be trained properly?).

Why val: a GNN on top of the cross-encoder needs cross-encoder scores the cross-encoder was not trained on. The train
queries are in-sample for it; the val queries are not, except the 340 that carry a pseudo label. So the 1,660 clean
val queries are the training set, 5-fold: every clean query is scored by a model that never saw it; the 340 and the
test queries are scored by the average of the 5 fold models.
Graph of a query: its non-train candidates (the B side of the two-case rule), edges to the 20 nearest by TF-IDF cosine
of title + store + features. Val holds no memory query, so only this side can be learned, and train candidates are
left out (on val they are never the answer, a model would learn exactly that).
  node features   z(CE), z(hybrid), catalog time prior (centred), cosine to the nearest / mean of the 5 nearest
  layer           h_i <- h_i + relu(W [h_i ; sum_j a_ij h_j]),   a_ij = softmax_j(c cos_ij + q(h_i) . k(h_j))   (2 layers, 16 dims)
  output          meta'_i = meta_i + w . h_i      (w starts at 0, so the model starts as the current ranking)
  loss            cross-entropy of softmax(meta' / t + prior) over the non-train candidates, t = 1.2
"mlp" = the same network with the neighbour sum removed: what a learned re-weighting of the node features gives
without any graph. 3 seeds each, outputs averaged.
Then the full m5a pipeline on meta' (two-case rule, gate, inverted softmax) as in graph_final_probe.py, with the
correction as it is and centred per query (mean 0 over the non-train candidates).
Run from the repo root: python src/probes/gnn_rerank_probe.py   (needs outputs/cache/feat26.pkl; CPU, a few minutes)
Writes new files only (2021190616_m13*.csv)."""
import json, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F_
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import Gate, lsm, two_case
from utils import load_data, set_seed, train_val_split, write_submission

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time(); TT = 1.2; K = 20
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]; nq = len(va)
T, V = np.load(f"{OUT}/cands/{SC}_test_scores.npz"), np.load(f"{OUT}/cands/{SC}_val_scores.npz")
it, iv = T["idx"], V["idx"]; mt, mv = z(T["ce"]) + float(T["w"]) * z(T["hyb"]), z(V["ce"]) + float(V["w"]) * z(V["hyb"])
mem_tr = np.isin(ids, [q["item_id"] for q in tr]); gin = iv == gv[:, None]; rho = 1 - float(gin.any(1).mean())
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))
w = {"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5, "rate": 0.0}
pi0 = float(Fv["mem"].mean())
pseudo = {r["query_id"] for r in json.load(open(f"{OUT}/pseudo/final_teacher.json", encoding="utf-8"))}
clean = np.array([q["query_id"] not in pseudo for q in va])
print(f"val: {clean.sum()} clean queries, {(~clean).sum()} with a pseudo label", flush=True)

from sklearn.feature_extraction.text import TfidfVectorizer
txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(txt).astype(np.float32).tocsr()


def graphs(idx, mem):
    """kNN cosine among the non-train candidates of every query: (nq, 100, 100), 0 = no edge"""
    A = np.zeros((len(idx), 100, 100), np.float32)
    for q in range(len(idx)):
        C = (Y[idx[q]] @ Y[idx[q]].T).toarray(); np.fill_diagonal(C, 0)
        keep = ~mem[idx[q]]; C = C * keep[:, None] * keep[None, :]
        A[q] = np.where(C >= np.maximum(np.sort(C, 1)[:, -K][:, None], 1e-9), C, 0)
    return A


def feats(ce, hyb, lc, A, mask):
    lc0 = np.where(mask, lc - (lc * mask).sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1), 0)
    top = np.sort(A, 2)
    x = np.stack([z(ce), z(hyb), lc0, top[:, :, -1], top[:, :, -5:].mean(2)], 2).astype(np.float32)
    return torch.tensor(x * mask[:, :, None])


class GNN(torch.nn.Module):
    def __init__(self, d_in, graph=True, d=16, layers=2):
        super().__init__()
        self.graph = graph
        self.inp = torch.nn.Linear(d_in, d)
        self.q = torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False) for _ in range(layers)])
        self.k = torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False) for _ in range(layers)])
        self.c = torch.nn.Parameter(torch.full((layers,), 5.0))
        self.upd = torch.nn.ModuleList([torch.nn.Linear(2 * d, d) for _ in range(layers)])
        self.out = torch.nn.Linear(d, 1)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x, A):
        h = torch.relu(self.inp(x))
        for l in range(len(self.upd)):
            if self.graph:
                e = self.c[l] * A + self.q[l](h) @ self.k[l](h).transpose(1, 2) / h.size(-1) ** 0.5
                a = torch.softmax(e.masked_fill(A <= 0, -1e9), -1) * (A > 0).any(-1, keepdim=True)
                m = a @ h
            else:
                m = torch.zeros_like(h)
            h = h + self.drop(torch.relu(self.upd[l](torch.cat([h, m], -1))))
        return self.out(h).squeeze(-1)


def fit(x, A, meta, lc, mask, gold_col, graph, seed, epochs=150):
    torch.manual_seed(seed)
    net = GNN(x.size(-1), graph)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(epochs):
        net.train()
        logit = ((meta + net(x, A)) / TT + lc).masked_fill(~mask, -1e9)
        loss = F_.cross_entropy(logit, gold_col)
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


Av = graphs(iv, Fv["mem"]); maskv = ~Fv["mem"][iv]
xv = feats(V["ce"], V["hyb"], lcv, Av, maskv); Avt, mvt, lcvt, maskvt = torch.tensor(Av), torch.tensor(mv), torch.tensor(lcv, dtype=torch.float32), torch.tensor(maskv)
has = gin.any(1); gcol = torch.tensor(gin.argmax(1))
print(f"val graphs built ({time.time() - t0:.0f}s); gold among the candidates for {has.mean():.4f} of val", flush=True)
SEEDS = (42, 43, 44); NF = 5
fold = np.full(nq, -1); cl = np.where(clean)[0]; fold[cl] = np.random.default_rng(42).permutation(len(cl)) % NF
set_seed()
models, delta_v = {}, {}
for kind in ("mlp", "gnn"):
    d = np.zeros((nq, 100), np.float32); models[kind] = []
    for f in range(NF):
        trn = torch.tensor((fold >= 0) & (fold != f) & has)
        nets = [fit(xv[trn], Avt[trn], mvt[trn], lcvt[trn], maskvt[trn], gcol[trn], kind == "gnn", s) for s in SEEDS]
        models[kind] += nets
        with torch.no_grad():
            te = torch.tensor(fold == f)
            d[fold == f] = torch.stack([m(xv[te], Avt[te]) for m in nets]).mean(0).numpy()
    with torch.no_grad():                                     # the 340 pseudo-labelled val queries: all fold models
        te = torch.tensor(fold < 0)
        d[fold < 0] = torch.stack([m(xv[te], Avt[te]) for m in models[kind]]).mean(0).numpy()
    delta_v[kind] = d * maskv
    print(f"{kind} trained ({time.time() - t0:.0f}s); mean |delta| on val {np.abs(d[maskv]).mean():.3f}", flush=True)

hit = lambda s: (top10(np.where(maskv, s + TT * lcv, -np.inf), iv) == gv[:, None]).any(1).astype(float)
rng = np.random.default_rng(42); B = rng.integers(0, nq, (5000, nq))


def ci(a, b, m=None):
    m = np.ones(nq, bool) if m is None else m
    d = (b - a)[m]; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1) * 100
    return f"{a[m].mean():.4f} -> {b[m].mean():.4f} ({100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}])"


h0 = hit(mv)
print("\nranking without train items + catalog prior, val R@10 (cross-fitted):")
for kind in ("mlp", "gnn"):
    h = hit(mv + delta_v[kind])
    print(f"  {kind}: all 2,000 {ci(h0, h)} | clean 1,660 {ci(h0, h, clean)}", flush=True)
print(f"  gnn against mlp: all {ci(hit(mv + delta_v['mlp']), hit(mv + delta_v['gnn']))}", flush=True)

# ---- test: average of the fold models, in chunks
delta_t = {k: np.zeros((len(it), 100), np.float32) for k in models}
for s in range(0, len(it), 2000):
    sl = slice(s, s + 2000); A = graphs(it[sl], Ft["mem"]); mk = ~Ft["mem"][it[sl]]
    x = feats(T["ce"][sl], T["hyb"][sl], lct[sl], A, mk); A = torch.tensor(A)
    with torch.no_grad():
        for k in models:
            delta_t[k][sl] = torch.stack([m(x, A) for m in models[k]]).mean(0).numpy() * mk
print(f"test scored ({time.time() - t0:.0f}s)", flush=True)

ref = np.array([r.strip().split(",")[1:] for r in open(f"{OUT}/submissions/2021190616_m5a.csv", encoding="utf-8").read().strip().split("\n")[1:]])
ref_i = np.vectorize(pos.get)(ref)


def run(tag, sv_in, st_in, note, base=None):
    t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(sv_in, ~mem_tr[iv], t)[gin].mean())), 1)
    kw = dict(t=t, w=w, cat_w=1.0, outside=5, rho=rho)
    _, ev, dv, prv = two_case(sv_in, iv, Fv, p=.5, lcat=lcv, **kw); _, et, dt, prt = two_case(st_in, it, Ft, p=.5, lcat=lct, **kw)
    d18 = two_case(st_in, it, F18, lcat=lct18, **kw)[2]
    g = Gate(dv, d18, pi0); col = lambda p: np.clip(np.asarray(p, float).reshape(-1, 1), 1e-12, 1 - 1e-12)
    sv = two_case(sv_in, iv, Fv, p=col(g.posterior(dv, prv)), lcat=lcv, **kw)[0]
    st = two_case(st_in, it, Ft, p=col(g.posterior(dt, prt)), lcat=lct, **kw)[0]
    hv = (top10(sv, ev) == gv[:, None]).any(1).astype(float)
    tt = top10(inv_softmax(st, et, n, 2.0, 0.5), et)
    write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    ov = np.mean([len(set(a) & set(b)) for a, b in zip(tt, ref_i)])
    print(f"{tag:5s} {note:22s} t {t} | val R@10 (non-memory, no hub) " + (ci(base, hv) + " | clean " + ci(base, hv, clean) if base is not None else f"{hv.mean():.4f}")
          + f" | train in test top-10 {Ft['mem'][tt].sum(1).mean():.2f} | vs m5a: overlap {ov:.2f}/10, same rank-1 {np.mean(tt[:, 0] == ref_i[:, 0]):.3f}", flush=True)
    return hv, tt


np.savez_compressed("outputs/cache/gnn_delta.npz", **{f"{k}_val": v for k, v in delta_v.items()}, **{f"{k}_test": v for k, v in delta_t.items()})


def centred(d, mask):
    """the correction with mean 0 over the non-train candidates of a query: the order inside that list is the same,
    but the list as a whole no longer moves against the train candidates (which keep their score)"""
    return np.where(mask, d - (d * mask).sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1), 0)


maskt = ~Ft["mem"][it]
print("\nfull pipeline:")
base, tt = run("m13r", mv, mt, "no graph term (m5a)")
print("   equals m5a:", bool((ids[tt] == ref).all()))
run("m13a", mv + delta_v["gnn"], mt + delta_t["gnn"], "trained GNN", base)
run("m13b", mv + delta_v["mlp"], mt + delta_t["mlp"], "trained MLP, no graph", base)
print(f"mean of the GNN correction over the non-train candidates: val {delta_v['gnn'][maskv].mean():+.3f}, test {delta_t['gnn'][maskt].mean():+.3f}")
run("m13c", mv + centred(delta_v["gnn"], maskv), mt + centred(delta_t["gnn"], maskt), "trained GNN, centred", base)
run("m13d", mv + centred(delta_v["mlp"], maskv), mt + centred(delta_t["mlp"], maskt), "trained MLP, centred", base)
print(f"done ({time.time() - t0:.0f}s)")
