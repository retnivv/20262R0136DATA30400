# Which model predicts an item's review time from its catalog text best? (the time prior of the non-train side)
# Fit on the train-split items (target = median timestamp of the item's 5 train reviews), test on the val items.
#   ridge : TF-IDF (1-2 grams) + ridge regression (the model of src/two_case.py CatalogTime)
#   mlp   : the same TF-IDF features -> MLP (EmbeddingBag 256 -> 64 -> 1), epoch picked on 2,000 held-out train items
#   bert  : bert-base-uncased, mean pooling -> linear, fine-tuned 3 epochs on the item text (<= 256 tokens)
# Then: val R@10 of meta + beta * Lcat with the train-split items removed (the side this prior is for).
# Writes OUT/cat_time_<model>.npz with the prediction for all catalog items (fuse_grid.py --cat_pred).
# usage (repo root): python src/probes/cat_time_models.py OUT [ridge mlp bert]
import sys, time
import numpy as np
import torch

sys.path.insert(0, "src")
from two_case import review_times
from utils import item_text, load_data, set_seed, train_val_split

OUT = sys.argv[1]; MODELS = sys.argv[2:] or ["ridge", "mlp", "bert"]
set_seed(); dev = "cuda" if torch.cuda.is_available() else "cpu"
cat, full, test = load_data("data"); tr, va = train_val_split(full); pos = {c["item_id"]: i for i, c in enumerate(cat)}
texts = [item_text(c)[:3000] for c in cat]
i_tr, i_va = np.array([pos[q["item_id"]] for q in tr]), np.array([pos[q["item_id"]] for q in va])
y_tr, y_va = np.median(review_times(tr), 1), np.median(review_times(va), 1); mu, sd = y_tr.mean(), y_tr.std()
gv = i_va
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
V = np.load("outputs/cands/final_teacher_val_scores.npz"); iv = V["idx"]; mv = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
mem = np.zeros(len(cat), bool); mem[i_tr] = True; mc = mem[iv]


def kde(sample, bw=0.3):
    grid = np.arange(-26, 26.01, 0.05); d = np.exp(-0.5 * ((grid[:, None] - sample[None, :]) / bw) ** 2).mean(1) + 1e-6
    d = np.log(d / d.sum()); return lambda x: d[np.clip(((x + 26) / 0.05).round().astype(int), 0, len(d) - 1)]


def report(name, pred):
    res = y_va - pred[i_va]; rng = np.random.default_rng(0)
    print(f"[{name}] val items: R2 {1 - res.var() / y_va.var():.3f}, residual std {res.std():.2f} y, mean |error| {np.abs(res).mean():.2f} y", flush=True)
    l1, l0 = kde(res), kde((y_va[:, None] - pred[rng.integers(0, len(cat), (len(va), 50))]).ravel()[::5])
    d = y_va[:, None] - pred[iv]; L = l1(d) - l0(d); out = []
    for beta in (0, 0.5, 1.0, 1.5, 2.0):
        s = np.where(mc, -1e9, mv + 1.1 * beta * L); o = np.take_along_axis(iv, np.argsort(-s, 1)[:, :10], 1)
        out.append(f"beta {beta}: {float((o == gv[:, None]).any(1).mean()):.4f} / {float((o[:, 0] == gv).mean()):.4f}")
    print(f"   val R@10 / R@1, train-split items removed: " + " | ".join(out), flush=True)
    np.savez(f"{OUT}/cat_time_{name}.npz", pred=pred.astype(np.float32))


preds = {}
if "ridge" in MODELS or "mlp" in MODELS:
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=400000).fit_transform(texts).tocsr().astype(np.float32)
if "ridge" in MODELS:
    from sklearn.linear_model import Ridge
    preds["ridge"] = Ridge(alpha=1.0).fit(X[i_tr], y_tr).predict(X); report("ridge", preds["ridge"])
if "mlp" in MODELS:
    t0 = time.time(); perm = np.random.default_rng(42).permutation(len(i_tr)); fit, held = perm[:-2000], perm[-2000:]
    net = torch.nn.ModuleDict({"emb": torch.nn.EmbeddingBag(X.shape[1], 256, mode="sum"),
                               "top": torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))}).to(dev)
    torch.nn.init.normal_(net["emb"].weight, std=0.02)

    def fwd(rows, drop=0.0):
        sub = X[rows]; w = torch.tensor(sub.data); ind = torch.tensor(sub.indices, dtype=torch.long); off = torch.tensor(sub.indptr[:-1], dtype=torch.long)
        if drop: w = w * (torch.rand(len(w)) > drop) / (1 - drop)
        return net["top"](net["emb"](ind.to(dev), off.to(dev), per_sample_weights=w.to(dev)))[:, 0]

    def predict(rows):
        net.eval()
        with torch.no_grad(): return np.concatenate([fwd(rows[a:a + 1024]).cpu().numpy() for a in range(0, len(rows), 1024)]) * sd + mu

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); best = (9e9, None, 0)
    for ep in range(1, 11):
        net.train(); o = np.random.default_rng(ep).permutation(fit)
        for a in range(0, len(o), 128):
            b = o[a:a + 128]; loss = torch.nn.functional.mse_loss(fwd(i_tr[b], 0.2), torch.tensor((y_tr[b] - mu) / sd, dtype=torch.float32, device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
        e = float(((predict(i_tr[held]) - y_tr[held]) ** 2).mean()); r2v = 1 - ((predict(i_va) - y_va) ** 2).mean() / y_va.var()
        print(f"   mlp epoch {ep}: held-out train MSE {e:.3f} (R2 {1 - e / y_tr[held].var():.3f}) | val R2 {r2v:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if e < best[0]: best = (e, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); print(f"   mlp: epoch {best[2]} kept (held-out train items)")
    preds["mlp"] = predict(np.arange(len(cat))); report("mlp", preds["mlp"]); del net; torch.cuda.empty_cache()
if "bert" in MODELS:
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    t0 = time.time(); tok = AutoTokenizer.from_pretrained("bert-base-uncased"); enc = AutoModel.from_pretrained("bert-base-uncased").to(dev)
    head = torch.nn.Linear(768, 1).to(dev); EP, BS = 3, 32

    def fwd(rows):
        b = tok([texts[i] for i in rows], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            h = enc(**b).last_hidden_state
        m = b["attention_mask"][:, :, None]; h = h.float()
        return head((h * m).sum(1) / m.sum(1))[:, 0]

    def predict(rows):
        enc.eval(); out = []; o = np.argsort([len(texts[i]) for i in rows])
        with torch.no_grad():
            for a in range(0, len(o), 128): out.append(fwd(rows[o[a:a + 128]]).float().cpu().numpy())
        p = np.empty(len(rows), np.float32); p[o] = np.concatenate(out); return p * sd + mu

    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=3e-5, weight_decay=0.01)
    steps = EP * ((len(i_tr) + BS - 1) // BS); sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for ep in range(1, EP + 1):
        enc.train(); o = np.random.default_rng(42 + ep).permutation(len(i_tr))
        for k, a in enumerate(range(0, len(o), BS)):
            b = o[a:a + BS]; loss = torch.nn.functional.mse_loss(fwd(i_tr[b]), torch.tensor((y_tr[b] - mu) / sd, dtype=torch.float32, device=dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            if k % 100 == 0: print(f"   bert epoch {ep} step {k} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        print(f"   bert epoch {ep}: val R2 {1 - ((predict(i_va) - y_va) ** 2).mean() / y_va.var():.3f} ({time.time() - t0:.0f}s)", flush=True)
    preds["bert"] = predict(np.arange(len(cat))); report("bert", preds["bert"])
import os
for k in ("ridge", "mlp", "bert"):  # models made by an earlier run join the averages
    if k not in preds and os.path.exists(f"{OUT}/cat_time_{k}.npz"): preds[k] = np.load(f"{OUT}/cat_time_{k}.npz")["pred"].astype(float)
if len(preds) > 1:
    names = list(preds)
    for combo in [names] + [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]:
        if len(combo) > 1: report("avg_" + "_".join(combo), np.mean([preds[k] for k in combo], 0))
