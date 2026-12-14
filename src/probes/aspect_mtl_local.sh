#!/bin/bash
# Aspect-enhanced bi-encoder by multi-task learning, pilot on the laptop GPU (RTX 4060 Laptop, 8 GB), 2026-12-13.
# Question (user, lecture "Search 3": Multi-Aspect Dense Retrieval / TaxoIndex): does training the bi-encoder to
# also predict the aspects of the item (taxonomy nodes, indicative phrases) improve the candidates?
# Every arm is the bi-encoder pilot bi_chunks_c510 of src/probes/biencoder_local.sh (bert-base-uncased, first
# 4,000 train queries, 3 epochs, batch 32, in-batch + 3 BM25 hard negatives, chunks <= 510 tokens) plus the
# heads of src/probes/aspect_mtl_finetune.py:
#   both01   topic + phrase heads, weight 0.1 each
#   both05   topic + phrase heads, weight 0.5 each
#   cat01    topic head only, 0.1          phr01   phrase head only, 0.1       (same with 05)
#   base     heads off (= bi_chunks_c510 again, a control for run-to-run noise)
# Baseline (outputs/bi/summary.txt, bi_chunks_c510): dense R@10 0.4255 / R@100 0.8140, hybrid a=0.3 0.6145 / 0.9160.
# Pass mark set before the run: hybrid R@100 at least +1 point (0.9260), with or without the aspect score.
# About 25 min per arm (training 18 min + catalog and val encoding). Keeps Windows and the display awake, stops the
# job if the GPU stays at >= 93 C for 3 minutes.
# usage: bash src/probes/aspect_mtl_local.sh [ARMS...]      (PYTHON=... picks the interpreter; default: both01 both05)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
ARMS=${*:-"both01 both05"}
OUT=outputs/bi
mkdir -p $OUT/logs
export PYTHONUNBUFFERED=1

"$PY" -c "import ctypes, time; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003); time.sleep(4 * 3600)" &
AWAKE=$!
(
  hot=0
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null)
    echo "$(date '+%H:%M:%S') $t" >> $OUT/logs/gpu_temp_mtl.log
    c=${t%%,*}
    if [ "${c:-0}" -ge 93 ]; then hot=$((hot + 1)); else hot=0; fi
    if [ $hot -ge 3 ]; then
      echo "$(date '+%H:%M:%S') GPU >= 93 C for 3 min: stopping the job" >> $OUT/logs/gpu_temp_mtl.log
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*aspect_mtl_finetune.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      hot=0
    fi
    sleep 60
  done
) &
GUARD=$!
trap 'kill $AWAKE $GUARD 2>/dev/null' EXIT

for arm in $ARMS; do
  case $arm in
    both01) W="--lam_t 0.1 --lam_p 0.1" ;;
    both05) W="--lam_t 0.5 --lam_p 0.5" ;;
    cat01)  W="--lam_t 0.1 --lam_p 0" ;;
    cat05)  W="--lam_t 0.5 --lam_p 0" ;;
    phr01)  W="--lam_t 0 --lam_p 0.1" ;;
    phr05)  W="--lam_t 0 --lam_p 0.5" ;;
    base)   W="--lam_t 0 --lam_p 0" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  name=mtl_$arm
  echo "$(date '+%H:%M:%S') start $name"
  "$PY" src/probes/aspect_mtl_finetune.py --name $name $W > $OUT/logs/$name.log 2>&1
  echo "$(date '+%H:%M:%S') end $name (exit $?)"
  grep -E "^\[aspect\]|^\[val-recall\].*(dense only|aspect only|a=0.3)" $OUT/logs/$name.log
done
echo "$(date '+%H:%M:%S') all done"
