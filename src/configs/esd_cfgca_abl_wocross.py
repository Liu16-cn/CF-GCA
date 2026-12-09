from configs.esd_cfgca_abl_a_cl import Config as AblationACLConfig


class Config(AblationACLConfig):
    """Component ablation: CF-GCA without cross-attention (w/o Cross-Attn).

    Keeps the final ESD recipe (MemoCMT recipe + masked contrastive loss) but
    removes the dual-stream cross-modal attention: each stream is refined by
    its own residual feed-forward path without any cross-modal information,
    and the two independent streams are concatenated only before the final
    multi-head self-attention and classifier.

    Run:
        cd scripts
        python train.py -cfg ../src/configs/esd_cfgca_abl_wocross.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_cross_attention = False
        self.name = "CF-GCA_ESD_abl_wocross"

        for key, value in kwargs.items():
            setattr(self, key, value)
