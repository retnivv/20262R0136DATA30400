#!/bin/bash
# The learned combiner (src/ltr_fuse.py, failure log F7, report section 5 negative result (i)) repeated on the scores
# of the FINAL pipeline (e5 bi-encoder, DAPT cross-encoder), 2026-12-19, CPU. ltr_fuse.py is run unchanged; it reads
# fixed file names from <res_dir>/cands and <res_dir>/pseudo, so the e5 files are copied under those names into a
# staging folder:
#   hybrid_bert_{val,test}.npz          <- hybrid_e5_{val,test}.npz                (BM25 + e5 bi-encoder, top 100)
#   st_final_{val,test}_scores.npz      <- final_ce_e5_dapt_{val,test}_scores.npz  (final cross-encoder, depth 100)
#   rerank_bert_{val,test}_scores.npz   <- final_teacher_e5_dapt_{...}_scores.npz  (teacher cross-encoder, depth 30)
#   pseudo/final.json                   <- pseudo/final_teacher_e5_dapt.json       (pseudo labels of the final CE)
# Writes outputs/re_cpu/ltr/submissions/2021190616_ltr_*.csv and outputs/re_cpu/ltr/logs/ltr_fuse_result.json.
# usage: bash src/analysis/ltr_e5_rerun.sh      (PYTHON=... picks the interpreter)
set -eo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
S=outputs/re_cpu/ltr_res
O=outputs/re_cpu/ltr
mkdir -p $S/cands $S/pseudo $O
for sp in val test; do
  cp outputs/cands/hybrid_e5_$sp.npz $S/cands/hybrid_bert_$sp.npz
  cp outputs/cands/final_ce_e5_dapt_${sp}_scores.npz $S/cands/st_final_${sp}_scores.npz
  cp outputs/cands/final_teacher_e5_dapt_${sp}_scores.npz $S/cands/rerank_bert_${sp}_scores.npz
done
cp outputs/pseudo/final_teacher_e5_dapt.json $S/pseudo/final.json
"$PY" src/ltr_fuse.py --data_dir data --res_dir $S --out_dir $O
