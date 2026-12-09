from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """P1-a: unfreeze the top 6 HuBERT layers (session-disjoint).

    The submitted recipe keeps HuBERT almost fully frozen (top 2 layers). Under
    a leakage-free protocol the biggest lever is a better adapted audio
    representation, so this variant fine-tunes the top 6 transformer layers at
    the existing small audio LR. Everything else -- recipe, folds, metrics --
    is identical to ``iemocap_cv_sd.py``.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_ft6.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_ft/CF-GCA_ft6 --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.audio_unfreeze_last_layers = 6
        self.audio_encoder_lr = 1e-5  # unchanged: isolate depth, not LR
        self.name = "CF-GCA_IEMOCAP_SD_ft6"

        for key, value in kwargs.items():
            setattr(self, key, value)
