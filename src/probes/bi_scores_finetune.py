"""src/finetune.py, unchanged, plus one side output: the full val score matrix of the trained bi-encoder
(2,000 queries x 50,000 items, float32) saved to <out_dir>/cache/<name>_val_dense.npy, so that two bi-encoders can be
fused afterwards (src/probes/bi_e5_compare.py). Training, evaluation and every printed number are those of
finetune.py: the script's source is executed as it is and only eval_hybrid is wrapped to keep the score batches
it already computes.

Run from src/ with the arguments of finetune.py (needs --eval_hybrid):
  python probes/bi_scores_finetune.py --model intfloat/e5-base --query_mode chunks --c_budget 510 ... --name bi_e5v1_c510
"""
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
code = (SRC / "finetune.py").read_text(encoding="utf-8")
head, tail = code.split('if __name__ == "__main__":')
ns = {"__name__": "finetune_scores", "__file__": str(SRC / "finetune.py")}
exec(compile(head, str(SRC / "finetune.py"), "exec"), ns)
orig = ns["eval_hybrid"]


def eval_hybrid(ret, val, catalog, item_emb, pos_of, args, *a, **kw):
    got, fs = [], ret.full_scores

    def tee(qrep, emb, batch=128):
        for d in fs(qrep, emb, batch):
            got.append(np.asarray(d, dtype=np.float32))
            yield d

    ret.full_scores = tee
    res = orig(ret, val, catalog, item_emb, pos_of, args, *a, **kw)
    ret.full_scores = fs
    path = Path(args.out_dir) / "cache" / f"{args.name}_val_dense.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.vstack(got))
    print(f"val dense scores {np.vstack(got).shape} -> {path}", flush=True)
    return res


ns["eval_hybrid"] = eval_hybrid
ns["__name__"] = "__main__"
exec(compile('if __name__ == "__main__":' + tail, str(SRC / "finetune.py"), "exec"), ns)
