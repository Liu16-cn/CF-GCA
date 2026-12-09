from configs.memocmt import Config as MemoCMTConfig


class Config(MemoCMTConfig):
    """MemoCMT baseline, session-disjoint protocol + the SAME training-time
    degradation augmentation as ``iemocap_cv_sd_aug.py``.

    This is the fairness control for Route A: if augmentation improves
    robustness, it must be shown against a baseline that received the identical
    augmentation, otherwise the gain could be attributed to augmentation alone
    rather than to the contrastive-feedback gating.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/memocmt_sd_aug.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_aug/MemoCMT_aug --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cv_folds = 5
        self.cv_group_by = "session"
        self.name = "MemoCMT_IEMOCAP_SD_aug"

        # Identical augmentation parameters to iemocap_cv_sd_aug.py.
        self.train_aug_enabled = True
        self.train_aug_p_noise = 0.35
        self.train_aug_snr_range = (0.0, 20.0)
        self.train_aug_p_drop = 0.25
        self.train_aug_drop_range = (0.2, 0.8)
        self.train_aug_p_missing = 0.05
        self.train_aug_p_conflict = 0.0
        self.train_aug_conflict_audio_prob = 0.5

        for key, value in kwargs.items():
            setattr(self, key, value)
