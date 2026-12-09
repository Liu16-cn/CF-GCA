from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint P2a: same mechanism, but beta starts at 5 instead of 1.

    The submitted mechanism adds ``beta * similarity`` to the gate logit. With
    ``beta`` initialised at 1 the learned value stays at ~1.02 and the gate
    barely reacts to corruption (measured: a 28% similarity drop changes the gate
    by 0.9%). This variant keeps the mechanism identical and only starts ``beta``
    higher, so the model can learn to use the feedback strongly if it is useful.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_beta5.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_mech/CF-GCA_beta5 --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sim_scale_init = 5.0
        self.trainable_sim_scale = True
        self.name = "CF-GCA_IEMOCAP_SD_beta5"

        for key, value in kwargs.items():
            setattr(self, key, value)
