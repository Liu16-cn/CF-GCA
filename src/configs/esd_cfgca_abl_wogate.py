from configs.esd_cfgca_abl_a_cl import Config as AblationACLConfig


class Config(AblationACLConfig):
    """Component ablation: CF-GCA without the gating unit (w/o Gating).

    Keeps the final ESD recipe (MemoCMT recipe + masked contrastive loss) but
    bypasses the contrastive-enhanced gate: the cross-attention output is
    added directly to the query (residual connection), so the similarity
    feedback has no effect either.

    Run:
        cd scripts
        python train.py -cfg ../src/configs/esd_cfgca_abl_wogate.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_gating = False
        self.name = "CF-GCA_ESD_abl_wogate"

        for key, value in kwargs.items():
            setattr(self, key, value)
