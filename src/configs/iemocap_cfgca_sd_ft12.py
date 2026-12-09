from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """P1-a: unfreeze the top 12 HuBERT layers (session-disjoint).

    Deeper audio fine-tuning than ``iemocap_cfgca_sd_ft6.py``; same audio LR so
    the sweep isolates depth only.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_ft12.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_ft/CF-GCA_ft12 --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.audio_unfreeze_last_layers = 12
        self.audio_encoder_lr = 1e-5
        self.name = "CF-GCA_IEMOCAP_SD_ft12"

        for key, value in kwargs.items():
            setattr(self, key, value)
