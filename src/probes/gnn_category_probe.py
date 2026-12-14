"""The trained candidate-graph GNN of gnn_rerank_probe.py with category edges (user question, 2026-12-14: "connect
the items of one category and train a GNN on that graph").

gnn_rerank_probe.py trained the GNN on text edges only (20 nearest candidates by TF-IDF cosine); graph_smooth_probe.py
tried category edges, but without learned weights. This fills the missing cell: category edges + a trained GNN.
Same protocol: nodes = the non-train candidates of a query, 5-fold cross-fit on the 1,660 clean val queries x 3 seeds,
the output is added to meta = z(CE) + z(hybrid), R@10 of the ranking without train items + catalog time prior
(a ranking inside one list, so it does not move with the balance between the two lists).
Category of a node: none of these nodes has a true category (only train items do), so it is the leaf a TF-IDF +
logistic classifier predicts from the item text (as graph_smooth_probe.py).
  mlp              no edges, 5 node features (as before)
  mlp + share      no edges, + the share of the candidates that carry the node's leaf as a 6th feature
  text             edges to the 20 nearest candidates by text (as before; run on GPU here, so not bit-identical)
  leaf             edges between candidates of the same predicted leaf
  text + leaf      both edge types, each with its own attention (two relations)
  leaf, oracle     as leaf, but the gold item of the query carries its true leaf (what a perfect classifier would add)
Run from the repo root: python src/probes/gnn_category_probe.py      (needs outputs/cache/feat26.pkl; val only)
"""
import json, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F_
sys.path.insert(0, "src")
from final_fuse import top10, z
from utils import item_text, load_data, set_seed, train_val_split

OUT = "outputs/aws_results/results_1212_0853/outputs"; SC = "final_ce"; t0 = time.time(); TT = 1.2; K = 20
dev = "cuda" if torch.cuda.is_available() else "cpu"
cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); nq = len(va)
V = np.load(f"{OUT}/cands/{SC}_val_scores.npz"); iv = V["idx"]; mv = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
gin = iv == gv[:, None]
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open("outputs/cache/feat26.pkl", "rb"))
pseudo = {r["query_id"] for r in json.load(open(f"{OUT}/pseudo/final_teacher.json", encoding="utf-8"))}
clean = np.array([q["query_id"] not in pseudo for q in va]); maskv = ~Fv["mem"][iv]

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(txt).astype(np.float32).tocsr()
paths = [l.strip() for l in open("data/category_taxonomy.txt", encoding="utf-8") if l.strip()]; cid = {p_: i for i, p_ in enumerate(paths)}
Xi = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2), max_features=300000, dtype=np.float32).fit_transform([item_text(c) for c in cat])
tp = np.array([pos[q["item_id"]] for q in tr]); ty = np.array([cid[q["category_path"]] for q in tr]); vy = np.array([cid[q["category_path"]] for q in va])
leaf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, tol=1e-4, random_state=42, n_jobs=-1).fit(Xi[tp], ty).predict(Xi)
print(f"leaf classifier: {(leaf[gv] == vy).mean():.4f} right on the val gold items", flush=True)
leaf_or = leaf.copy(); leaf_or[gv] = vy

A_text = np.zeros((nq, 100, 100), np.float32)
for q in range(nq):
    C = (Y[iv[q]] @ Y[iv[q]].T).toarray(); np.fill_diagonal(C, 0)
    C = C * maskv[q][:, None] * maskv[q][None, :]
    A_text[q] = np.where(C >= np.maximum(np.sort(C, 1)[:, -K][:, None], 1e-9), C, 0)


def leaf_graph(lf):
    l = lf[iv]; A = ((l[:, :, None] == l[:, None, :]) & ~np.eye(100, dtype=bool)[None]).astype(np.float32)
    return A * maskv[:, :, None] * maskv[:, None, :]


A_leaf, A_leaf_or = leaf_graph(leaf), leaf_graph(leaf_or)
lc0 = np.where(maskv, lcv - (lcv * maskv).sum(1, keepdims=True) / np.maximum(maskv.sum(1, keepdims=True), 1), 0)
top = np.sort(A_text, 2)
x5 = np.stack([z(V["ce"]), z(V["hyb"]), lc0, top[:, :, -1], top[:, :, -5:].mean(2)], 2).astype(np.float32) * maskv[:, :, None]
share = lambda A: (A.sum(2) / np.maximum(maskv.sum(1, keepdims=True) - 1, 1))[:, :, None].astype(np.float32)
has = gin.any(1); gcol = torch.tensor(gin.argmax(1), device=dev)
print(f"graphs built ({time.time() - t0:.0f}s) on {dev}; same-leaf neighbours of a non-train candidate: {A_leaf.sum(2)[maskv].mean():.1f} "
      f"of {maskv.sum(1).mean() - 1:.1f}; gold candidate: {A_leaf.sum(2)[gin & maskv].mean():.1f} (oracle leaf {A_leaf_or.sum(2)[gin & maskv].mean():.1f})", flush=True)


class GNN(torch.nn.Module):
    def __init__(self, d_in, n_rel, d=16, layers=2):
        super().__init__()
        self.inp = torch.nn.Linear(d_in, d)
        self.q = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)])
        self.k = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)])
        self.c = torch.nn.Parameter(torch.full((layers, max(n_rel, 1)), 5.0))
        self.upd = torch.nn.ModuleList([torch.nn.Linear((1 + max(n_rel, 1)) * d, d) for _ in range(layers)])
        self.out = torch.nn.Linear(d, 1)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x, As):
        h = torch.relu(self.inp(x))
        for l in range(len(self.upd)):
            ms = []
            for r, A in enumerate(As):
                e = self.c[l, r] * A + self.q[l][r](h) @ self.k[l][r](h).transpose(1, 2) / h.size(-1) ** 0.5
                ms.append((torch.softmax(e.masked_fill(A <= 0, -1e9), -1) * (A > 0).any(-1, keepdim=True)) @ h)
            if not As:
                ms = [torch.zeros_like(h)]
            h = h + self.drop(torch.relu(self.upd[l](torch.cat([h] + ms, -1))))
        return self.out(h).squeeze(-1)


mvt, lct_, maskt = torch.tensor(mv, device=dev), torch.tensor(lcv, dtype=torch.float32, device=dev), torch.tensor(maskv, device=dev)
SEEDS = (42, 43, 44); NF = 5
fold = np.full(nq, -1); cl = np.where(clean)[0]; fold[cl] = np.random.default_rng(42).permutation(len(cl)) % NF


def crossfit(x, As, epochs=150):
    x = torch.tensor(x, device=dev); As = [torch.tensor(A, device=dev) for A in As]
    d = np.zeros((nq, 100), np.float32); nets_all = []
    for f in list(range(NF)) + [-1]:
        te = torch.tensor(fold == f, device=dev)
        if f >= 0:
            trn = torch.tensor((fold >= 0) & (fold != f) & has, device=dev); nets = []
            for s in SEEDS:
                torch.manual_seed(s); net = GNN(x.size(-1), len(As)).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
                for _ in range(epochs):
                    net.train()
                    logit = ((mvt[trn] + net(x[trn], [A[trn] for A in As])) / TT + lct_[trn]).masked_fill(~maskt[trn], -1e9)
                    loss = F_.cross_entropy(logit, gcol[trn])
                    opt.zero_grad(); loss.backward(); opt.step()
                nets.append(net.eval())
            nets_all += nets
        else:
            nets = nets_all                                         # the 340 pseudo-labelled val queries: all fold models
        with torch.no_grad():
            d[fold == f] = torch.stack([m(x[te], [A[te] for A in As]) for m in nets]).mean(0).cpu().numpy()
    return d * maskv


hit = lambda s: (top10(np.where(maskv, s + TT * lcv, -np.inf), iv) == gv[:, None]).any(1).astype(float)
rng = np.random.default_rng(42)


def ci(a, b, m=None):
    m = np.ones(nq, bool) if m is None else m
    d = (b - a)[m]; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1) * 100
    return f"{a[m].mean():.4f} -> {b[m].mean():.4f} ({100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}])"


set_seed(); h0 = hit(mv); res = {}
x6, x6o = np.concatenate([x5, share(A_leaf)], 2), np.concatenate([x5, share(A_leaf_or)], 2)
runs = [("mlp", x5, []), ("mlp + share", x6, []), ("text", x5, [A_text]), ("leaf", x6, [A_leaf]),
        ("text + leaf", x6, [A_text, A_leaf]), ("leaf, oracle", x6o, [A_leaf_or]), ("text + leaf, oracle", x6o, [A_text, A_leaf_or])]
print("\nranking without train items + catalog prior, val R@10 (cross-fitted):")
for name, x, As in runs:
    res[name] = hit(mv + crossfit(x, As))
    line = f"  {name:20s} all 2,000 {ci(h0, res[name])} | clean 1,660 {ci(h0, res[name], clean)}"
    if As:
        line += f" | against mlp + share: {ci(res['mlp + share'], res[name])}"
    if name in ("text + leaf", "leaf"):
        line += f" | against text: {ci(res['text'], res[name])}"
    print(line + f"   ({time.time() - t0:.0f}s)", flush=True)
print(f"done ({time.time() - t0:.0f}s)")
