#!/usr/bin/env bash
# Session-disjoint (leave-one-session-out) main results for IEMOCAP:
#   1) CF-GCA   5 folds x 1 seed (seed 0)
#   2) MemoCMT  5 folds x 1 seed (seed 0)   <- same protocol, matched baseline
#
# Every fold trains on the remaining four sessions and is evaluated on the held
# out one; the validation subset used for early stopping / best-checkpoint
# selection is carved from the four training sessions only.
#
# Usage (on the server, from anywhere):
#   bash scripts/run_sd_main.sh
#   OUT_ROOT=/data/runs/SD_main PYTHON=python bash scripts/run_sd_main.sh
#
# Long runs: use tmux/screen or nohup, e.g.
#   nohup bash scripts/run_sd_main.sh > sd_main.log 2>&1 &
#
# Resuming after a preemption: simply run the same command again. Passed
# --skip_existing, so folds already present in results_per_fold.csv are reused.
set -u

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-working/checkpoints/IEMOCAP/SD_main}"
SEEDS="${SEEDS:-0}"

mkdir -p "$OUT_ROOT"

echo "=============================================================="
echo " session-disjoint main run"
echo "   python : $PYTHON"
echo "   out    : $OUT_ROOT  (relative paths are resolved from scripts/)"
echo "   seeds  : $SEEDS"
echo "=============================================================="

status_cfgca=0
status_memocmt=0

echo
echo "=== [1/2] CF-GCA  (session-disjoint, 5 folds) ==="
"$PYTHON" train.py \
    -cfg ../src/configs/iemocap_cv_sd.py \
    --seeds "$SEEDS" \
    --cv_dir "$OUT_ROOT/CF-GCA" \
    --skip_existing || status_cfgca=$?

echo
echo "=== [2/2] MemoCMT (session-disjoint, 5 folds, matched protocol) ==="
"$PYTHON" train.py \
    -cfg ../src/configs/memocmt.py \
    --k_folds 5 \
    --cv_group_by session \
    --seeds "$SEEDS" \
    --cv_dir "$OUT_ROOT/MemoCMT" \
    --skip_existing || status_memocmt=$?

echo
echo "=============================================================="
echo " done. exit codes: CF-GCA=$status_cfgca  MemoCMT=$status_memocmt"
echo " results:"
echo "   $OUT_ROOT/CF-GCA/results_per_fold.csv   (+ summary.txt, cv.log)"
echo "   $OUT_ROOT/MemoCMT/results_per_fold.csv  (+ summary.txt, cv.log)"
echo
echo " paired comparison after both finish:"
echo "   python compare_runs.py --a $OUT_ROOT/CF-GCA --b $OUT_ROOT/MemoCMT \\"
echo "       --name_a CF-GCA --name_b MemoCMT --out $OUT_ROOT/compare_cfgca_vs_memocmt.csv"
echo "=============================================================="

if [ "$status_cfgca" -ne 0 ] || [ "$status_memocmt" -ne 0 ]; then
    exit 1
fi
exit 0
