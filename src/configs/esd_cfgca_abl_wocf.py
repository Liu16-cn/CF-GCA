from configs.esd_cfgca_abl_a_cl import Config as AblationACLConfig


class Config(AblationACLConfig):
    """Component ablation: CF-GCA without the similarity feedback (w/o CF).

    Keeps the final ESD recipe (MemoCMT recipe + masked contrastive loss) but
    removes the soft-aligned similarity feedback from the gating unit: the
    gate then relies only on the concatenated query/attention features. The
    contrastive loss is still active (it only stops feeding the gate).

    Run:
        cd scripts
        python train.py -cfg ../src/configs/esd_cfgca_abl_wocf.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_similarity_feedback = False
        self.name = "CF-GCA_ESD_abl_wocf"

        for key, value in kwargs.items():
            setattr(self, key, value)
