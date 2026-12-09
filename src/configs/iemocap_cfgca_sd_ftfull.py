from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """P1-a: fully unfreeze the HuBERT encoder (session-disjoint).

    The strongest fine-tuning setting in the sweep: the whole audio encoder
    (including the CNN feature extractor) is trainable at ``audio_encoder_lr``.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_ftfull.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_ft/CF-GCA_ftfull --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.audio_unfreeze = True
        self.audio_unfreeze_last_layers = 0  # irrelevant once fully unfrozen
        self.audio_encoder_lr = 1e-5
        self.name = "CF-GCA_IEMOCAP_SD_ftfull"

        for key, value in kwargs.items():
            setattr(self, key, value)
