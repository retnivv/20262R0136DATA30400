"""After the pilot of src/probes/listattn_local.sh: does the list layer use the other candidates, and does the list
size matter (trained on lists of 8, applied to 30)? Re-applies the saved layer (<name>_list.pt) to the saved pair
vectors (<name>_val_pairs.npz) with other list sizes, on CPU, no scoring pass.
  30        all 30 candidates in one list (the pilot's readout; must reproduce <name>_val_scores.npz)
  1         every candidate alone: the layer cannot see any other candidate
  8 / 15    the 30 candidates split into lists of that size, by hybrid rank ("rank") or at random ("random", seed 42)
R@10 / R@1 of CE alone and CE + z(hybrid), paired bootstrap against the readout with 30.
usage (repo root): python src/probes/listattn_listsize.py [name]        (default listattn2)
"""
import sys
import numpy as np
import torch
sys.path.insert(0, "src"); sys.path.insert(0, "src/probes")
from utils import load_data, train_val_split
from rerank_listattn import ListHead

name = sys.argv[1] if len(sys.argv) > 1 else "listattn2"; AB = "outputs/ab/cands"
cat, full, _ = load_data("data"); _, val = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gold = np.array([pos[q["item_id"]] for q in val]); nq = len(val)
J = np.load(f"{AB}/{name}_val_scores.npz"); idx = J["idx"]; K = idx.shape[1]
c = np.load(f"{AB}/hybrid_c510_val.npz"); a = float(c["alpha"]); hyb = a * c["bm25"][:, :K] + (1 - a) * c["dense"][:, :K]
P = np.load(f"{AB}/{name}_val_pairs.npz"); logit, vec, n_chunks = P["logit"], P["vec"].astype(np.float32), P["n_chunks"]
sd = torch.load(f"{AB}/{name}_list.pt"); layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("enc.layers."))
head = ListHead(768, layers, d=vec.shape[1]); head.load_state_dict(sd); head.eval()
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
rng = np.random.default_rng(42)


@torch.no_grad()
def scores(size, order):
    out, p = np.empty((nq, K), dtype=np.float32), 0
    for i, ch in enumerate(n_chunks):
        v = torch.as_tensor(vec[p:p + K * ch]).view(K, ch, -1).transpose(0, 1)      # (chunks, K, d)
        lg = torch.as_tensor(logit[p:p + K * ch]).view(K, ch).transpose(0, 1)       # (chunks, K)
        perm = torch.as_tensor(rng.permutation(K)) if order == "random" else torch.arange(K)
        term = torch.empty_like(lg)
        for s in range(0, K, size):
            g = perm[s:s + size]
            term[:, g] = head(v[:, g])
        out[i] = torch.logsumexp(lg + term, 0).numpy(); p += K * ch
    return out


def hits(ce, w, k=10):
    return (np.take_along_axis(idx, np.argsort(-(z(ce) + w * z(hyb)), 1)[:, :k], 1) == gold[:, None]).any(1).astype(float)


B = np.random.default_rng(42).integers(0, nq, (5000, nq))


def ci(x, y):
    d = y - x; bs = d[B].mean(1) * 100
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


S = {"30": scores(K, "rank")}
print(f"reproduces the pilot readout: max |diff| {np.abs(S['30'] - J['ce']).max():.4f}")
S["no term"] = np.load(f"{AB}/{name}_val_base.npy")
for size, order in ((1, "rank"), (8, "rank"), (8, "random"), (15, "rank"), (15, "random")):
    S[f"{size} {order}" if size > 1 else "1"] = scores(size, order)
print(f"{name}: R@10 (R@1); difference to the list of 30 in R@10")
for k, ce in S.items():
    row = []
    for w, label in ((0.0, "CE alone"), (1.0, "CE + hybrid")):
        row.append(f"{label} {hits(ce, w).mean():.4f} ({hits(ce, w, 1).mean():.4f})" + ("" if k == "30" else f" {ci(hits(S['30'], w), hits(ce, w))}"))
    print(f"  {k:10s} " + "   ".join(row))
t30 = S["30"] - S["no term"]; t1 = S["1"] - S["no term"]
print(f"pooled term, list of 30 vs alone: mean |.| {np.abs(t30).mean():.3f} vs {np.abs(t1).mean():.3f}, "
      f"correlation within a query {np.mean([np.corrcoef(t30[i], t1[i])[0, 1] for i in range(nq)]):.3f}")
