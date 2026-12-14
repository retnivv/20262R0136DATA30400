"""A GNN over an item - category graph, in the way of the Pinterest example of lecture 15 (PinSage, KDD 2018).
User question, 2026-12-14: "connect the items of one category as a graph and train a GNN on it, as in the lecture?"

PinSage: every pin has a content vector from a frozen encoder; pins that sit on the same boards are neighbours; a GNN
layer mixes a pin's vector with its neighbours' vectors and is trained with a retrieval loss (query pin -> related pin).
Here: item = pin, category = board.
  content vector   frozen bi-encoder (outputs/ckpt/ft_bert_listwise_neg3_ep8, the only one on the laptop): the items
                   and the five-review query live in one space
  graph            item - leaf category - item, item - level-3 parent - item. Only the train items have a category;
                   every other item gets the leaf a TF-IDF + logistic classifier predicts from its own text
  neighbour sets   all other items of the leaf / of the level-3 parent / the 10 nearest items inside the leaf (PinSage
                   also keeps the most important neighbours only) / the 10 nearest items of the whole catalog (a graph
                   that uses no category, as a control)
  part 1           no learned weight (LightGCN / SGC form):  e_i' = norm(e_i + a m_i);  a < 0 = contrast with the category
  part 2           trained GraphSAGE layer:  e_i' = norm(e_i + U relu(V [e_i ; m_i ; ...])),  U starts at 0   ("sage")
                   and a lighter one, one weight per dimension and neighbour set:  e_i' = norm(e_i + d0 * e_i + sum_r d_r * m_i^r)  ("diag")
                   loss = softmax cross-entropy of q . e' / tau over the whole catalog (the bi-encoder's own loss)
                   First run (lr 1e-3, 50 / 100 / 200 steps; outputs/ab/logs/pinsage_category_probe_lr1e-3.log): the layer
                   without any graph already lost at 50 steps (hybrid R@10 0.6620 -> 0.6360) and fell apart by 200 (dense
                   R@10 0.165): with 1,600 answers it learns which items are answers. Stopped; this version uses a
                   smaller step (sage lr 2e-4, diag lr 5e-3) and earlier checkpoints (10 / 25 / 50 / 100 steps).
Which queries can train the layer: the encoder was fitted on the 18,000 train queries (in-sample, their loss is already
low), so the layer is cross-fitted on val, 5 folds x 3 seeds (scores of the seeds averaged); one variant adds the train
queries. "mlp" = the same layer without neighbours: what the extra trained weights give without any graph.
Val has no query whose answer is a train item, so a layer trained on val can learn "lower the train items". The
"non-train only" columns rank the gold item among the non-train items and are free of that.
Pass mark, set before the run: hybrid R@100 (the candidate list the cross-encoder reads) +1.0 over the base and above
the no-graph control.

Run from the repo root: python src/probes/pinsage_category_probe.py     (GPU; embeddings cached in outputs/cache)
"""
import ctypes, os, sys, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F_
sys.path.insert(0, "src")
from bm25 import BM25
from finetune import RETRIEVER_KEYS, Retriever
from hybrid import retriever_config, zscore
from utils import item_text, load_data, query_text, set_seed, train_val_split

if os.name == "nt":
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003))
set_seed(); t0 = time.time(); dev = "cuda"; TAU = 0.05; CACHE = "outputs/cache/pinsage_emb.npz"
cat, full, test = load_data("data"); tr, va = train_val_split(full); n, nq = len(cat), len(va)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); tp = np.array([pos[q["item_id"]] for q in tr])
mem = np.zeros(n, bool); mem[tp] = True
alpha = float(np.load("outputs/cands/hybrid_bert_val.npz")["alpha"])

bm25 = BM25(3.0, 1.0).fit([item_text(c) for c in cat])
qb = bm25.query_matrix([query_text(q) for q in va], "log")
zb = np.vstack([zscore((qb[s:s + 500] @ bm25.W).toarray()).astype(np.float32) for s in range(0, nq, 500)])
print(f"bm25 done ({time.time() - t0:.0f}s)", flush=True)
if os.path.exists(CACHE):
    Z = np.load(CACHE); E, Qv, Qt = Z["E"], Z["Qv"], Z["Qt"]
else:
    a = SimpleNamespace(ckpt="outputs/ckpt/ft_bert_listwise_neg3_ep8", eval_bs=128, **{k: None for k in RETRIEVER_KEYS})
    ret = Retriever(retriever_config(a), dev); ret.qp, ret.pp = "", ""
    E, Qv, Qt = (np.asarray(x, dtype=np.float32) for x in (ret.encode_items(cat), ret.encode_queries(va), ret.encode_queries(tr)))
    np.savez(CACHE, E=E, Qv=Qv, Qt=Qt); del ret; torch.cuda.empty_cache()
print(f"embeddings ready ({time.time() - t0:.0f}s): items {E.shape}, val {Qv.shape}, train {Qt.shape}", flush=True)

# ---- category of every item: true for the train-split items, predicted for the rest (as graph_smooth_probe.py)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
paths = [l.strip() for l in open("data/category_taxonomy.txt", encoding="utf-8") if l.strip()]; cid = {p_: i for i, p_ in enumerate(paths)}
par = np.unique([p_.rsplit(" > ", 1)[0] for p_ in paths], return_inverse=True)[1]
Xi = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2), max_features=300000, dtype=np.float32).fit_transform([item_text(c) for c in cat])
ty = np.array([cid[q["category_path"]] for q in tr]); vy = np.array([cid[q["category_path"]] for q in va])
clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, tol=1e-4, random_state=42, n_jobs=-1).fit(Xi[tp], ty)
leaf = clf.predict(Xi); acc = float((leaf[gv] == vy).mean()); leaf[tp] = ty
leaf_or = leaf.copy(); leaf_or[gv] = vy                               # oracle: the val gold items get their true leaf
size = np.bincount(leaf, minlength=len(paths))
print(f"leaf classifier {acc:.4f} right on the val gold items; items per leaf: median {np.median(size[leaf]):.0f} "
      f"(as seen by an item), per level-3 parent {np.median(np.bincount(par[leaf])[par[leaf]]):.0f} ({time.time() - t0:.0f}s)", flush=True)

Et, Qvt, Qtt = (torch.tensor(x, device=dev) for x in (E, Qv, Qt))
zbt = torch.tensor(zb, device=dev); memt = torch.tensor(mem, device=dev); gvt = torch.tensor(gv, device=dev); gtt = torch.tensor(tp, device=dev)


def group_mean(g):
    """mean vector of the other items of the group (0 if the item is alone), unit length"""
    g = torch.tensor(g, device=dev); S = torch.zeros(int(g.max()) + 1, Et.size(1), device=dev).index_add_(0, g, Et)
    c = torch.bincount(g).float()[g]
    return F_.normalize((S[g] - Et) * (c > 1)[:, None], dim=-1)


def knn_mean(g=None, k=10):
    """mean vector of the k nearest items by cosine, inside the group if one is given"""
    gt = None if g is None else torch.tensor(g, device=dev); out = torch.zeros_like(Et)
    for s in range(0, n, 2000):
        sim = Et[s:s + 2000] @ Et.T
        if gt is not None:
            sim = sim.masked_fill(gt[s:s + 2000, None] != gt[None, :], -2.0)
        sim[torch.arange(sim.size(0)), torch.arange(s, s + sim.size(0))] = -2.0
        v, i = sim.topk(k, 1); ok = (v > -1).float()
        out[s:s + 2000] = (Et[i] * ok[:, :, None]).sum(1)
    return F_.normalize(out, dim=-1)


M = {"leaf": group_mean(leaf), "level 3": group_mean(par[leaf]), "leaf, 10 nearest": knn_mean(leaf),
     "catalog, 10 nearest (no category)": knn_mean(None), "leaf, oracle for the answer": group_mean(leaf_or)}
print(f"neighbour vectors built ({time.time() - t0:.0f}s); cosine of an item to its leaf mean {(Et * M['leaf']).sum(1).mean():.3f}, "
      f"to its 10 nearest in the leaf {(Et * M['leaf, 10 nearest']).sum(1).mean():.3f}", flush=True)


@torch.no_grad()
def ranks(S, q):
    """rank of the gold item for val queries q given dense scores S: dense / hybrid, over all items / non-train items"""
    g = gvt[q]; ar = torch.arange(len(q), device=dev); out = {}
    zd = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
    for name, X in (("d", S), ("h", alpha * zbt[q] + (1 - alpha) * zd)):
        above = X > X[ar, g][:, None]
        out[name] = (above.sum(1) + 1).cpu().numpy(); out[name + "n"] = ((above & ~memt[None]).sum(1) + 1).cpu().numpy()
    return out


rng = np.random.default_rng(42); B = rng.integers(0, nq, (5000, nq))


def ci(a, b):
    d = (b.astype(float) - a.astype(float)); bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


def row(name, r, base=None, ctrl=None):
    f = lambda k, c: float(np.mean(r[k] <= c))
    s = (f"{name:60s} dense {f('d', 10):.4f} / {f('d', 100):.4f} | hybrid {f('h', 10):.4f} / {f('h', 100):.4f} | non-train only: "
         f"dense {f('dn', 10):.4f} / {f('dn', 100):.4f}, hybrid {f('hn', 10):.4f} / {f('hn', 100):.4f}")
    if base is not None:
        s += f" | hybrid R@100 vs base {ci(base['h'] <= 100, r['h'] <= 100)}, non-train only {ci(base['hn'] <= 100, r['hn'] <= 100)}"
    if ctrl is not None:
        s += f" | vs mlp, non-train only: hybrid R@100 {ci(ctrl['hn'] <= 100, r['hn'] <= 100)}, dense R@10 {ci(ctrl['dn'] <= 10, r['dn'] <= 10)}"
    print(s, flush=True)


allq = torch.arange(nq, device=dev)
base = ranks(Qvt @ Et.T, allq)
print("\ncolumns: R@10 / R@100")
row("base (frozen bi-encoder)", base)
with torch.no_grad():
    rt = np.concatenate([((Qtt[s:s + 2000] @ Et.T) > (Qtt[s:s + 2000] * Et[gtt[s:s + 2000]]).sum(1, keepdim=True)).sum(1).cpu().numpy() + 1
                         for s in range(0, len(tr), 2000)])
print(f"the 18,000 train queries (in-sample for the encoder): dense R@10 {np.mean(rt <= 10):.4f}, R@100 {np.mean(rt <= 100):.4f}")

print("\n== part 1: no learned weight, e' = norm(e + a m)")
GRID = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0]
ev, od = np.arange(nq) % 2 == 0, np.arange(nq) % 2 == 1
for gname, m in M.items():
    rs = [base] + [ranks(Qvt @ F_.normalize(Et + a * m, dim=-1).T, allq) for a in GRID]
    for key, c, label in (("h", 100, "hybrid R@100"), ("d", 10, "dense R@10"), ("hn", 100, "hybrid R@100, non-train only")):
        h = np.array([r[key] <= c for r in rs]); a1, a2 = h[:, ev].mean(1).argmax(), h[:, od].mean(1).argmax()
        held = np.where(ev, h[a2], h[a1])
        print(f"  {gname:34s} {label:28s} held-out {held.mean():.4f} (a {([0.0] + GRID)[a1]}/{([0.0] + GRID)[a2]}; {ci(h[0], held)}) | a = "
              + "  ".join(f"{a:+.2f}: {v:.4f}" for a, v in zip(GRID, h[1:].mean(1))), flush=True)


class Sage(torch.nn.Module):
    def __init__(self, n_rel, d=768, r=64):
        super().__init__()
        self.V = torch.nn.Linear(d * (1 + n_rel), r); self.U = torch.nn.Linear(r, d); self.drop = torch.nn.Dropout(0.1)
        torch.nn.init.zeros_(self.U.weight); torch.nn.init.zeros_(self.U.bias)

    def forward(self, x):
        return F_.normalize(x[:, :768] + self.U(torch.relu(self.V(self.drop(x)))), dim=-1)


class Diag(torch.nn.Module):
    def __init__(self, n_rel, d=768):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1 + n_rel, d))

    def forward(self, x):
        return F_.normalize(x[:, :768] + (x.view(x.size(0), -1, 768) * self.w[None]).sum(1), dim=-1)


CK = (10, 25, 50, 100); NF = 5; SEEDS = (42, 43, 44); LR = {"sage": 2e-4, "diag": 5e-3}
fold = np.random.default_rng(42).permutation(nq) % NF


def crossfit(rels, extra=False, form="sage"):
    """ranks of every val query from layers that never saw it, at each checkpoint"""
    x = torch.cat([Et] + [M[r] for r in rels], 1)
    S = {c: torch.zeros(nq, n, device="cpu") for c in CK}
    for f in range(NF):
        trq, teq = torch.tensor(np.where(fold != f)[0], device=dev), torch.tensor(np.where(fold == f)[0], device=dev)
        for seed in SEEDS:
            torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed)
            net = (Sage if form == "sage" else Diag)(len(rels)).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR[form], weight_decay=1e-2)
            for step in range(1, max(CK) + 1):
                net.train(); Ep = net(x)
                loss = F_.cross_entropy(Qvt[trq] @ Ep.T / TAU, gvt[trq])
                if extra:
                    b = torch.randint(0, len(tr), (2048,), device=dev, generator=g)
                    loss = loss + F_.cross_entropy(Qtt[b] @ Ep.T / TAU, gtt[b])
                opt.zero_grad(); loss.backward(); opt.step()
                if step in CK:
                    with torch.no_grad():
                        net.eval(); S[step][teq.cpu()] += (Qvt[teq] @ net(x).T).cpu() / len(SEEDS)
    out = {}
    for c in CK:
        parts = [ranks(S[c][s:s + 500].to(dev), allq[s:s + 500]) for s in range(0, nq, 500)]
        out[c] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


print(f"\n== part 2: trained layer, cross-fitted on val (5 folds x 3 seeds); checkpoints after {CK} steps; lr {LR}")
FULL = ["leaf", "level 3", "leaf, 10 nearest"]; KNN = ["catalog, 10 nearest (no category)"]
variants = [("sage", "mlp (no graph)", [], False), ("sage", "leaf", ["leaf"], False), ("sage", "leaf + level 3 + leaf 10 nearest", FULL, False),
            ("sage", "catalog, 10 nearest (no category)", KNN, False), ("sage", "leaf, oracle for the answer", ["leaf, oracle for the answer"], False),
            ("sage", "mlp (no graph) + train queries", [], True), ("sage", "leaf + level 3 + leaf 10 nearest + train queries", FULL, True),
            ("diag", "no graph", [], False), ("diag", "leaf + level 3 + leaf 10 nearest", FULL, False), ("diag", "catalog, 10 nearest (no category)", KNN, False),
            ("diag", "no graph + train queries", [], True), ("diag", "leaf + level 3 + leaf 10 nearest + train queries", FULL, True)]
ctrl = {}
for form, name, rels, extra in variants:
    res = crossfit(rels, extra, form)
    if not rels:
        ctrl[form, extra] = res
    for c in CK:
        row(f"{form}: {name} @{c}"[:60], res[c], base, None if not rels else ctrl[form, extra][c])
    print(f"   ({time.time() - t0:.0f}s)", flush=True)
print(f"done ({time.time() - t0:.0f}s)")
