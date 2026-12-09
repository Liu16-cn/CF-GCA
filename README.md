# CF-GCA: Contrastive-Feedback Gated Cross-Attention for Multimodal Emotion Recognition

Official implementation of *"Multimodal Emotion Recognition Based on Gated Cross-Attention Driven by Contrastive Feedback"* (Boting Liu, Yongping Huang).

CF-GCA is a text–audio emotion recognition model whose cross-modal fusion is driven by **contrastive feedback**: a soft-aligned cross-modal similarity, computed in the same projection space as a feature-level contrastive objective, is injected into a **Contrastive-Enhanced Gate (CEG)** that modulates how much cross-modal evidence is admitted at each position. Trained with **degradation augmentation**, CF-GCA matches strong baselines (MemoCMT, MIUST) on clean data while being markedly more robust to audio corruption and incomplete text, with an interpretable cross-modal reliability-modulation behaviour.

## Key results (IEMOCAP, session-disjoint leave-one-session-out)

| Method | Audio encoder | UW-ACC (%) |
|---|---|---|
| MemoCMT | HuBERT | 73.85 |
| CF-GCA (ours) | HuBERT | 73.73 ± 2.42 |
| MemoCMT | emotion2vec | 76.80 ± 2.07 |
| CF-GCA (ours) | emotion2vec | 77.21 ± 1.98 |
| MIUST | emotion2vec | 77.79 ± 2.33 |

Under audio corruption (0 dB SNR), CF-GCA trained with degradation augmentation outperforms the clean MemoCMT baseline by **+21.7 pp** unweighted accuracy, with no loss of clean accuracy.

## Requirements

- Python 3.8+
- PyTorch (with `torchaudio`), see [`environment.yml`](environment.yml) / [`requirements.txt`](requirements.txt)
- `transformers` (BERT) and `torchaudio` (HuBERT) — model weights are downloaded automatically on first use from the Hugging Face hub / torchaudio cache.

To use local copies of BERT instead of downloading, set `CF_GCA_BERT_PATH` to the directory containing `bert-base-uncased` weights.

## Datasets

- [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm) (access required from USC SAIL)
- [ESD](https://hltsingapore.github.io/ESD/) (Emotional Speech Dataset)

Preprocess each dataset into `.pkl` files with `scripts/preprocess.py` (see its docstring); the resulting `IEMOCAP_preprocessed/{train,val,test}.pkl` and `ESD_preprocessed/*.pkl` are placed under `scripts/`.

## Reproduction

All commands are run from `scripts/`.

```bash
# Unit tests (pure NumPy, no GPU)
cd .. && python -m unittest discover -s tests

cd scripts

# IEMOCAP — session-disjoint (leave-one-session-out, 5 folds), 3 seeds
python train.py -cfg ../src/configs/iemocap_cv_sd.py --seeds 0,1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_main/CF-GCA --skip_existing

# MemoCMT baseline (same protocol)
python train.py -cfg ../src/configs/memocmt.py --k_folds 5 --cv_group_by session --seeds 0,1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_main/MemoCMT --skip_existing

# CF-GCA with degradation augmentation (the robustness variant)
python train.py -cfg ../src/configs/iemocap_cv_sd_aug.py --seeds 0,1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug --skip_existing

# CF-GCA with emotion2vec audio features (encoder-ablation)
python train.py -cfg ../src/configs/iemocap_cv_sd_emotion2vec.py --seeds 0,1,2 \
    --cv_dir working/checkpoints/IEMOCAP/SD_emotion2vec/CF-GCA --skip_existing

# Component ablation (w/o CF / w/o Gating / w/o Cross-Attn / single-stream)
python run_iemocap_component_ablation.py --seeds 0,1,2

# beta (feedback-strength) sensitivity sweep
python run_beta_sweep.py --cfg ../src/configs/iemocap_cv_sd.py --betas 0,0.5,1,2,5 --seeds 0,1,2

# Robustness + gate analysis (audio noise / text dropout / text missing / conflict)
python eval_robustness.py --run_dir working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug \
    --cv_folds 5 --seeds 0,1,2 --out working/robustness/sd_cfgca_aug_fold
python analyze_gates.py --dir working/robustness/sd_cfgca_aug_fold
python check_similarity.py --dir working/robustness/sd_cfgca_aug_fold --plots

# MIUST baseline (re-implementation; requires emotion2vec features, see miust_baseline/)
cd ../miust_baseline
python extract_features.py --pkl_root ../scripts/IEMOCAP_preprocessed --out . \
    --emotion2vec_model iic/emotion2vec_base_finetuned --bert_model bert-base-uncased
python run_miust_sd.py --config config.yml --seed 0
```

## Evaluation protocol

- **IEMOCAP**: session-disjoint leave-one-session-out (5 folds). In each fold one session is held out for testing, the remaining four sessions are used for training, and a stratified 10% validation subset (carved from the training sessions) is used only for early stopping and best-checkpoint selection. Results are reported as the mean ± std over the five held-out sessions (averaged over 3 seeds).
- **ESD**: the official per-speaker partition.

## Metrics

- `UW_ACC` — unweighted (balanced) accuracy, equal to UAR.
- `Macro_F1` — macro-averaged F1.
- `ACC` — overall accuracy.

## Repository structure

```
src/            source code (models, data loaders, utils, configs, trainer)
scripts/        training / evaluation / analysis scripts
miust_baseline/ re-implementation of the MIUST baseline
tests/          unit tests (pure NumPy)
```

## Citation

If you use this code, please cite the paper (citation to be updated upon publication).

## License

[MIT License](LICENSE)
