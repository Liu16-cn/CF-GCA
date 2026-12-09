#!/usr/bin/env bash
# ============================================================================
# Route A: training-time degradation augmentation, session-disjoint protocol.
#
# Hypothesis: the gate never learned reliability modulation because training
# only saw clean pairs (EXPERIMENT_LOG.md 4.4: similarity detects noise with
# AUROC 0.72-0.81 but beta never moved). Augmenting training with the same
# noise / text-degradation families gives the feedback signal real variance.
#
# Fairness control: MemoCMT receives the IDENTICAL augmentation, so any
# robustness gain of CF-GCA_aug over MemoCMT_aug is attributable to the
# architecture, not to augmentation alone.
#
# Run from scripts/ on the GPU server. Every training stage is resumable
# (--skip_existing). Estimated cost: ~5 h per model per seed (5 folds).
# ============================================================================
set -e

AUG_CF=working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug
AUG_MEMO=working/checkpoints/IEMOCAP/SD_aug/MemoCMT_aug

# --- 1) CF-GCA + augmentation, 5 folds x seed 0 ------------------------------
python train.py -cfg ../src/configs/iemocap_cv_sd_aug.py --seeds 0 \
    --cv_dir "$AUG_CF" --skip_existing

# --- 2) MemoCMT + identical augmentation (fairness control) ------------------
python train.py -cfg ../src/configs/memocmt_sd_aug.py --seeds 0 \
    --cv_dir "$AUG_MEMO" --skip_existing

# --- 3) Clean fold-level paired comparisons ----------------------------------
# aug vs no-aug (same architecture): does augmentation cost clean accuracy?
python compare_runs.py --a "$AUG_CF" \
    --b working/checkpoints/IEMOCAP/SD_main/CF-GCA \
    --name_a CF-GCA_aug --name_b CF-GCA \
    --out "$AUG_CF/compare_aug_vs_base.csv"
# the headline comparison: CF-GCA_aug vs the strongest baseline (no aug)
python compare_runs.py --a "$AUG_CF" \
    --b working/checkpoints/IEMOCAP/SD_main/MemoCMT_retrain \
    --name_a CF-GCA_aug --name_b MemoCMT \
    --out "$AUG_CF/compare_aug_vs_memocmt.csv"
# augmentation effect on the baseline itself
python compare_runs.py --a "$AUG_MEMO" \
    --b working/checkpoints/IEMOCAP/SD_main/MemoCMT_retrain \
    --name_a MemoCMT_aug --name_b MemoCMT \
    --out "$AUG_MEMO/compare_aug_vs_base.csv"

# --- 4) Per-fold robustness + gate analysis on held-out sessions -------------
python eval_robustness.py --run_dir "$AUG_CF" --cv_folds 5 --seeds 0 \
    --out working/robustness/sd_cfgca_aug_fold
python analyze_gates.py --dir working/robustness/sd_cfgca_aug_fold
python check_similarity.py --dir working/robustness/sd_cfgca_aug_fold --plots

python eval_robustness.py --run_dir "$AUG_MEMO" --cv_folds 5 --seeds 0 \
    --out working/robustness/sd_memocmt_aug_fold

# Robustness deltas per condition: compare the 'uw_acc' columns of
#   working/robustness/sd_cfgca_aug_fold/robustness.csv   (CF-GCA_aug)
#   working/robustness/sd_memocmt_aug_fold/robustness.csv (MemoCMT_aug)
#   working/robustness/sd_memocmt_fold/robustness.csv     (MemoCMT, no aug)
# fold by fold (each file has one row per condition x fold).

# --- 5) OPTIONAL: extra seeds after reviewing seed-0 results -----------------
# R1-2 asks for run-to-run variability; add seeds 1,2 to BOTH models:
# python train.py -cfg ../src/configs/iemocap_cv_sd_aug.py --seeds 1,2 \
#     --cv_dir "$AUG_CF" --skip_existing
# python train.py -cfg ../src/configs/memocmt_sd_aug.py --seeds 1,2 \
#     --cv_dir "$AUG_MEMO" --skip_existing
# then re-run steps 3-4 with --seeds 0,1,2.

echo "Route A pipeline finished. Results under $AUG_CF and $AUG_MEMO"
