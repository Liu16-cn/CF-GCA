from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """P1-b: supervised contrastive loss (SupCon), session-disjoint.

    Replaces the instance-level contrastive loss with a supervised one that
    pulls same-emotion text/audio pairs together and pushes different emotions
    apart. This is the fix aimed at the measured root cause: the soft-aligned
    similarity only changed 3% under cross-modal conflict because the projection
    space was aligned for instance identity, not for emotion. Everything else is
    identical to ``iemocap_cv_sd.py``.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_supcon.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_ft/CF-GCA_supcon --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.contrastive_loss_type = "supcon"
        self.name = "CF-GCA_IEMOCAP_SD_supcon"

        for key, value in kwargs.items():
            setattr(self, key, value)
