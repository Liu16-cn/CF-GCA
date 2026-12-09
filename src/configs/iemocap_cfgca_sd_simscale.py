from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint P2b: multiplicative similarity feedback (attention_scale).

    Instead of adding ``beta * similarity`` to the gate logit (which saturates
    through the sigmoid), the similarity multiplies the cross-modal message:

        message = gate * attn_output * clamp(1 + beta * similarity, min=0)

    A pair whose modalities disagree (similarity below zero) can therefore switch
    the cross-modal message off instead of nudging a saturated gate. Everything
    else -- architecture, recipe, folds, metrics -- is identical to
    ``configs/iemocap_cv_sd.py``, so the comparison against
    ``SD_main/CF-GCA`` isolates the injection mechanism.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_sd_simscale.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_mech/CF-GCA_simscale --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sim_fusion = "attention_scale"
        self.sim_scale_init = 1.0
        self.trainable_sim_scale = True
        self.name = "CF-GCA_IEMOCAP_SD_simscale"

        for key, value in kwargs.items():
            setattr(self, key, value)
