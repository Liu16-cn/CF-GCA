from configs.iemocap_cv_sd import Config as SDConfig


class Config(SDConfig):
    """CF-GCA, session-disjoint protocol + **training-time degradation augmentation**.

    Route A: the AUROC diagnostic (EXPERIMENT_LOG.md 4.4) showed the soft-aligned
    similarity signal can detect audio noise (AUROC 0.72-0.81) and text
    degradation, but the gate never learned to use it because training only saw
    clean pairs. This config keeps the exact model / recipe / protocol of
    ``iemocap_cv_sd.py`` and adds stochastic per-sample degradation during
    training (noise / word-drop / missing text), so the similarity feedback has
    real variance to learn from.

    Conflict augmentation is OFF by default (``train_aug_p_conflict = 0``): the
    same diagnostic showed the similarity signal cannot detect semantic
    conflict (AUROC ~ 0.54), so it is not part of the mechanism hypothesis.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cv_sd_aug.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_aug/CF-GCA_aug --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "CF-GCA_IEMOCAP_SD_aug"

        # Training-time augmentation (training split only; val/test stay clean).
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
