"""Score propagation over an item graph (a GNN layer without learned weights) inside the FINAL pipeline (e5 bi-encoder,
DAPT cross-encoder, `best_e5_dapt`), 2026-12-19. The same test as src/probes/graph_final_probe.py, which was run on
the earlier pipeline (BERT bi-encoder, `m5a`): failure log F50, report section 5 negative result (iii).

    meta' = meta + b * A meta,   meta = z(CE) + w z(hybrid)
A averages meta over the k nearest of the 100 candidates by TF-IDF cosine of title + store + features (weights =
cosine, rows sum to 1). Then everything as src/final_fuse.py with the settings of the final submission (BEST of
run_final.sh, review bi-encoder outputs/cands/rm_e5_emb.npz, as logs/best_e5_dapt_fuse.json, hubness tau 2 lam 0.5): the two-case rule, the gate and
the temperature are refitted as in the pipeline.

How: final_fuse.main is run unchanged on a copy of the score files in OUT/cands whose "ce" column is meta' (with
"hyb" 0 and w 0) and final_fuse.z replaced by the identity, so that the fused score it starts from is exactly meta'.
The row b = 0 must give the files of best_e5_dapt (checked below).

Run from the repo root: python src/analysis/graph_e5_probe.py      (CPU; reads outputs/cands/final_ce_e5_dapt_*)
Writes only under outputs/re_cpu (submissions/2021190616_ge5_*.csv, logs/).
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, "src")
import final_fuse  # noqa: E402
from utils import load_data, train_val_split  # noqa: E402

SRC, OUT, SC = Path("outputs/cands"), Path("outputs/re_cpu"), "final_ce_e5_dapt"
REF = Path("outputs/submissions/2021190616_best_e5_dapt.csv")
VARIANTS = [(0, 0.0), (20, 0.5), (20, 1.0), (50, 1.5)]   # (k, b); "all" edges, the three settings submitted in F50
t0 = time.time()
(OUT / "cands").mkdir(parents=True, exist_ok=True)
cat, full, test = load_data("data")
tr, va = train_val_split(full)
ids = np.array([c["item_id"] for c in cat])
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va])
T, V = dict(np.load(SRC / f"{SC}_test_scores.npz")), dict(np.load(SRC / f"{SC}_val_scores.npz"))
z = final_fuse.z
meta = {s: z(D["ce"]) + float(D["w"]) * z(D["hyb"]) for s, D in (("test", T), ("val", V))}

txt = [" ".join(c[f] for f in ("title", "store", "features") if c.get(f))[:1500] for c in cat]
Y = TfidfVectorizer(min_df=2, max_df=0.1, ngram_range=(1, 2), sublinear_tf=True,
                    max_features=400000).fit_transform(txt).astype(np.float32).tocsr()


def propagate(idx, m, k):
    out = np.zeros_like(m)
    for q in range(len(idx)):
        C = (Y[idx[q]] @ Y[idx[q]].T).toarray()
        np.fill_diagonal(C, 0)
        kth = np.sort(C, 1)[:, -k][:, None]
        A = np.where(C >= np.maximum(kth, 1e-9), C, 0)
        out[q] = (A @ m[q]) / np.maximum(A.sum(1), 1e-9)
    return out


P = {}
for k in sorted({k for k, _ in VARIANTS if k}):
    P[k] = {s: propagate((T if s == "test" else V)["idx"], meta[s], k) for s in ("val", "test")}
    print(f"propagated k={k} ({time.time() - t0:.0f}s)", flush=True)

final_fuse.z = lambda x: x   # the score files below already hold the fused score
args = SimpleNamespace(data_dir="data", out_dir=str(OUT), student_id="2021190616", rule="two_case", p=0.5, zr_w=0.5,
                       zd_w=1.0, dense=["outputs/cands/rm_e5_emb.npz"], time_w=0.5, time_model="mix", help_w=0.5,
                       len_w=0.5, ver_w=0.5, rate_w=0.0, cat_w=1.0, gate="mass", outside=5, rev_w=1.0,
                       hub=[(2.0, 0.5)], primary="2:0.5")
read = lambda f: np.array([r.split(",")[1:] for r in Path(f).read_text(encoding="utf-8").strip().split("\n")[1:]])
ref = read(REF)
rng = np.random.default_rng(42)
B = rng.integers(0, len(va), (5000, len(va)))
base_hit = None
for k, b in VARIANTS:
    tag = f"ge5_k{k}_b{b:g}" if k else "ge5_base"
    for s, D in (("test", T), ("val", V)):
        m = meta[s] + (b * P[k][s] if k else 0)
        np.savez(OUT / "cands" / f"{tag}_{s}_scores.npz", idx=D["idx"], ce=m.astype(np.float32),
                 hyb=np.zeros_like(m, dtype=np.float32), w=0.0, depth=D["depth"])
    print(f"\n=== {tag}: k {k}, b {b} ===", flush=True)
    final_fuse.main(SimpleNamespace(**vars(args), scores=tag, tag=tag))
    for s in ("test", "val"):
        (OUT / "cands" / f"{tag}_{s}_scores.npz").unlink()   # copies only; the inputs stay in outputs/cands
    sub = read(OUT / "submissions" / f"2021190616_{tag}.csv")
    vt = json.loads((OUT / f"{tag}_val_top10.json").read_text())   # no hubness (val = non-memory side)
    hit = np.array([q["item_id"] in vt[q["query_id"]] for q in va], float)
    ci = ""
    if base_hit is None:
        base_hit = hit
    else:
        d = (hit - base_hit)[B].mean(1) * 100
        ci = (f" ({100 * (hit - base_hit).mean():+.2f} points, paired bootstrap 95% "
              f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}])")
    is_tr = np.isin(sub, [q["item_id"] for q in full])
    print(f"{tag}: val R@10 (non-memory, no hubness) {hit.mean():.4f}{ci} | train items in test top-10 "
          f"{is_tr.sum(1).mean():.2f} | test vs best_e5_dapt: identical {bool((sub == ref).all())}, overlap "
          f"{np.mean([len(set(a) & set(c)) for a, c in zip(sub, ref)]):.2f}/10, same rank-1 "
          f"{np.mean(sub[:, 0] == ref[:, 0]):.3f}", flush=True)
print(f"done ({time.time() - t0:.0f}s)")
