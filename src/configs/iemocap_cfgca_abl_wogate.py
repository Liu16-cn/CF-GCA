from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint ablation: **w/o gating** (the residual simply adds the cross-attention output).

    All parameters are kept (the gate projection is unused), so the variant
    isolates the behaviour of the gating unit rather than a change in capacity.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_abl_wogate.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_gating = False
        self.name = "CF-GCA_IEMOCAP_SD_noGate"

        for key, value in kwargs.items():
            setattr(self, key, value)
