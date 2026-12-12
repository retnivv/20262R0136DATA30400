#!/bin/bash
# Test-time augmentation for the final submission (run after run_final.sh). GPU (one L4).
# A cross-encoder from run_final.sh scores val + test again with the 5 reviews in a second, fixed order
# (seeded per query), and the CE scores of the K orders are averaged (src/rerank.py --tta K).
# Pass 0 (original order) is taken from run_final.sh's scores, so K=2 costs one extra scoring pass:
# ~25 min for val + ~4 h for test at depth 100 on an L4. Then the same fusion as run_final.sh.
# Local check (experiments.md, F34): +0.4 at depth 30 / +0.05 to +0.35 at depth 100 on val (small model);
# used for the final submission as an ensemble over review orders (user decision 2026-12-12).
#
#   input   outputs/ckpt/<CE>/model.pt, outputs/cands/<CE>_{val,test}_scores.npz (run_final.sh)
#   output  outputs/cands/<CE>_tta_{val,test}_scores.npz, outputs/submissions/<id>_<TAG>*.csv
#           (<TAG>_nohub.csv, <TAG>_t2_l0.5.csv, <TAG>_t4_l0.5.csv; <TAG>.csv = the PRIMARY setting)
#
# usage: bash run_tta.sh [DATA_DIR] [STUDENT_ID]
#        CES="final_teacher"       cross-encoders to do, in order (final_teacher -> tag teacher_tta,
#                                  final_ce -> tag final_tta)
#        K=2                       review orders averaged (pass 0 = original order)
#        HUB="2:0.5 4:0.5" PRIMARY=2:0.5 REV_W=1.0   fusion (as run_final.sh)
#        DRY_RUN=1                 print the commands only
set -o pipefail
DATA_DIR=${1:-data}
STUDENT_ID=${2:-2021190616}
PY=${PYTHON:-python}
CES=${CES:-final_teacher}
K=${K:-2}
HUB=${HUB:-"2:0.5 4:0.5"}
PRIMARY=${PRIMARY:-2:0.5}
REV_W=${REV_W:-1.0}
HYB=hybrid_c510
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs

step() {  # step <log name> <command...>: run it, keep a log, stop if it fails
  local name=$1; shift
  echo "$(date '+%m-%d %H:%M:%S') start $name"
  if [ -n "$DRY_RUN" ]; then echo "  $*"; return 0; fi
  "$@" > outputs/logs/$name.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %H:%M:%S') end $name (exit $rc)"
  [ $rc -eq 0 ] || { echo "!! $name failed, see outputs/logs/$name.log"; tail -20 outputs/logs/$name.log; exit $rc; }
}

for ce in $CES; do
  case $ce in final_teacher*) tag=teacher_tta ;; final_ce*) tag=final_tta ;; *) tag=${ce}_tta ;; esac
  for f in outputs/ckpt/$ce/model.pt outputs/cands/${ce}_val_scores.npz outputs/cands/${ce}_test_scores.npz; do
    [ -n "$DRY_RUN" ] || [ -f $f ] || { echo "!! missing $f (run run_final.sh first)"; exit 1; }
  done
  # the depth run_final.sh picked on val; pass 0 = its CE scores at that depth (saved as rerank.py --tta expects)
  depth=$([ -n "$DRY_RUN" ] && echo 100 || "$PY" -c "import numpy as np; print(int(np.load('outputs/cands/${ce}_val_scores.npz')['depth']))")
  echo "$ce: depth $depth, $K review orders -> ${ce}_tta, tag $tag"
  [ -n "$DRY_RUN" ] || "$PY" -c "
import numpy as np
for s in ('val', 'test'):
    ce = np.load(f'outputs/cands/${ce}_{s}_scores.npz')['ce'][:, :$depth]
    assert ce.shape[1] == $depth, ce.shape
    np.save(f'outputs/cands/${ce}_tta_{s}_tta0.npy', ce)
    print(f'pass 0 ({s}) from ${ce}_{s}_scores.npz', ce.shape)
" || exit 1
  step ${ce}_tta "$PY" src/rerank.py --data_dir $DATA_DIR --student_id $STUDENT_ID --init bert-base-uncased \
       --cands $HYB --max_len 512 --query_mode chunks --q_budget 320 --eval_bs 64 \
       --name ${ce}_tta --zero_shot --ckpt_in outputs/ckpt/$ce/model.pt --depths $depth --tta $K --tta_resume
  [ -n "$DRY_RUN" ] || grep -E "^\[val\]|^chosen" outputs/logs/${ce}_tta.log
  step ${tag}_fuse "$PY" src/final_fuse.py --data_dir $DATA_DIR --student_id $STUDENT_ID --scores ${ce}_tta \
       --tag $tag --rev_w $REV_W --hub $HUB --primary $PRIMARY
  [ -n "$DRY_RUN" ] || grep -v Warning outputs/logs/${tag}_fuse.log
done
echo "$(date '+%m-%d %H:%M:%S') all done"
