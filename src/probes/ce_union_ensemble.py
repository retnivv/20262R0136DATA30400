"""Second cross-encoders added to the final one WITHOUT new scoring (CPU, 1 min).

The final cross-encoder of the e5 + DAPT pipeline (final_ce_e5_dapt) scored the 100 hybrid_e5 candidates. Three other
cross-encoders exist with scores over other lists:
  old      final_ce of the BERT pipeline (results_1212_0853), over the 100 hybrid_c510 candidates
  teacher  final_teacher_e5_dapt, over the first 30 hybrid_e5 candidates
  oldt     final_teacher of the BERT pipeline (no pseudo labels), over the 100 hybrid_c510 candidates
Their per-query z-scores are looked up at the new candidates; a candidate the other model did not score gets that
model's lowest z-score of the query (it was outside that model's list). The sum
  ce' = z(ce_new) + a z(ce_old) + b z(ce_teacher) + c z(ce_oldt)
is written as outputs/cands/<name>_{val,test}_scores.npz with the idx / hyb / w of final_ce_e5_dapt, so
src/final_fuse.py --scores <name> and src/probes/fuse_grid.py (key alt=<name>) read it like any score file.
Run from the repo root: python src/probes/ce_union_ensemble.py name:a:b[:c] [name:a:b[:c] ...]
"""
import sys
import numpy as np
sys.path.insert(0, "src")
from utils import load_data, train_val_split

NEW, TEA = "outputs/cands/final_ce_e5_dapt", "outputs/cands/final_teacher_e5_dapt"
OLD = "outputs/aws_results/results_1212_0853/outputs/cands/final_ce"
OLDT = "outputs/cands/final_teacher"
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def lookup(idx, src_idx, src_val):
    out = np.empty(idx.shape, np.float32); hit = np.zeros(idx.shape, bool)
    for i in range(len(idx)):
        d = dict(zip(src_idx[i].tolist(), src_val[i].tolist())); lo = float(src_val[i].min())
        for j, it in enumerate(idx[i].tolist()):
            v = d.get(it); hit[i, j] = v is not None; out[i, j] = lo if v is None else v
    return out, hit


cat, full, _ = load_data("data"); _, va = train_val_split(full)
pos = {c["item_id"]: i for i, c in enumerate(cat)}; gv = np.array([pos[q["item_id"]] for q in va])
parts = {}
for split in ("val", "test"):
    N, O, T, U = (np.load(f"{p}_{split}_scores.npz") for p in (NEW, OLD, TEA, OLDT))
    zo, ho = lookup(N["idx"], O["idx"], z(O["ce"])); zt, ht = lookup(N["idx"], T["idx"], z(T["ce"])); zu, hu = lookup(N["idx"], U["idx"], z(U["ce"]))
    parts[split] = (N, z(N["ce"]), zo, zt, zu)
    print(f"{split}: old scores cover {ho.mean():.3f} of the new candidates ({ho[:, :30].mean():.3f} of the first 30), teacher {ht.mean():.3f}, oldt {hu.mean():.3f}")
N, zn, zo, zt, zu = parts["val"]; w = float(N["w"])
r10 = lambda ce: float((np.take_along_axis(N["idx"], np.argsort(-(z(ce) + w * z(N["hyb"])), 1)[:, :10], 1) == gv[:, None]).any(1).mean())
print(f"val R@10, CE + {w:g} z(hybrid): final_ce_e5_dapt alone {r10(zn):.4f}")
for spec in sys.argv[1:]:
    name, a, b, c = (spec.split(":") + ["0"])[:4]; a, b, c = float(a), float(b), float(c)
    for split in ("val", "test"):
        N, zn, zo, zt, zu = parts[split]
        if name != "-":   # "-" = print the val number only
            np.savez(f"outputs/cands/{name}_{split}_scores.npz", idx=N["idx"], hyb=N["hyb"], w=N["w"], ce=(zn + a * zo + b * zt + c * zu).astype(np.float32))
    N, zn, zo, zt, zu = parts["val"]
    print(f"{name}: old {a:g}, teacher {b:g}, oldt {c:g} -> val R@10 {r10(zn + a * zo + b * zt + c * zu):.4f}")
