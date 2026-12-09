#!/usr/bin/env bash
# ============================================================================
# Multi-seed expansion (seeds 0/1/2) for the two decisive evidence blocks.
#
#   A) emotion2vec clean comparison  -> "fusion architecture is NOT the
#      differentiator, the audio encoder is" (needs 3 models x 3 seeds).
#   B) augmentation robustness       -> the paper's headline contribution
#      (CF-GCA_aug vs MemoCMT_aug vs MemoCMT_noaug under corruption).
#
# Everything is resumable (--skip_existing / MIUST writes per-seed output dirs).
# Run from scripts/. Estimated total ~13h serial; parallelize across GPUs if
# you have more than one.
# ============================================================================
set -e

SEEDS="0,1,2"

# ---------------------------------------------------------------------------
# A) emotion2vec clean comparison
# ---------------------------------------------------------------------------
# CF-GCA + emotion2vec: add seeds 1,2 (seed 0 already done)
python train.py -cfg ../src/configs/iemocap_cv_sd_emotion2vec.py --seeds 1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_emotion2vec/CF-GCA --skip_existing

# MemoCMT + emotion2vec: add seeds 1,2
python train.py -cfg ../src/configs/memocmt_sd_emotion2vec.py --seeds 1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_emotion2vec/MemoCMT --skip_existing

# MIUST: seeds 0,1,2 (seed 53 was only the author's reported seed; align to ours)
cd ../miust_baseline
for s in 0 1 2; do
    python run_miust_sd.py --config config.yml --seed $s --output output/seed$s
done
cd ../scripts

# ---------------------------------------------------------------------------
# B) augmentation robustness (the headline)
# ---------------------------------------------------------------------------
# CF-GCA + augmentation: add seeds 1,2
python train.py -cfg ../src/configs/iemocap_cv_sd_aug.py --seeds 1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug --skip_existing

# MemoCMT + augmentation: add seeds 1,2
python train.py -cfg ../src/configs/memocmt_sd_aug.py --seeds 1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_aug/MemoCMT_aug --skip_existing

# Re-run robustness + gate analysis with all three seeds
python eval_robustness.py --run_dir working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug \
    --cv_folds 5 --seeds 0,1,2 --out working/robustness/sd_cfgca_aug_fold
python analyze_gates.py --dir working/robustness/sd_cfgca_aug_fold
python check_similarity.py --dir working/robustness/sd_cfgca_aug_fold --plots

python eval_robustness.py --run_dir working/checkpoints/IEMOCAP/SD_aug/MemoCMT_aug \
    --cv_folds 5 --seeds 0,1,2 --out working/robustness/sd_memocmt_aug_fold

# ---------------------------------------------------------------------------
# Clean fold-level paired comparisons (now 3 seeds per fold)
# ---------------------------------------------------------------------------
python compare_runs.py --a working/checkpoints/IEMOCAP/SD_emotion2vec/CF-GCA \
    --b working/checkpoints/IEMOCAP/SD_emotion2vec/MemoCMT \
    --name_a CF-GCA_e2v --name_b MemoCMT_e2v \
    --out working/checkpoints/IEMOCAP/SD_emotion2vec/compare_cfgca_vs_memocmt.csv

python compare_runs.py --a working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug \
    --b working/checkpoints/IEMOCAP/SD_aug/MemoCMT_aug \
    --name_a CF-GCA_aug --name_b MemoCMT_aug \
    --out working/checkpoints/IEMOCAP/SD_aug/compare_cfgca_aug_vs_memocmt_aug.csv

python compare_runs.py --a working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug \
    --b working/checkpoints/IEMOCAP/SD_main/MemoCMT_retrain \
    --name_a CF-GCA_aug --name_b MemoCMT_noaug \
    --out working/checkpoints/IEMOCAP/SD_aug/compare_cfgca_aug_vs_memocmt_noaug.csv

echo "Multi-seed expansion finished. Sync results back and review."
