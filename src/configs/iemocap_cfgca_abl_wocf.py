from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint ablation: **w/o similarity feedback** (w/o CF).

    Identical to ``configs/iemocap_cv_sd.py`` except that the soft-aligned
    cross-modal similarity is no longer injected into the gate
    (``use_similarity_feedback = False``); the gate still sees
    ``[query; attention_output]`` and the contrastive loss is still active. This
    is the IEMOCAP counterpart of ``esd_cfgca_abl_wocf.py`` and the cell the
    reviewers asked for ("ablations only on ESD").

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_abl_wocf.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_similarity_feedback = False
        self.name = "CF-GCA_IEMOCAP_SD_noCF"

        for key, value in kwargs.items():
            setattr(self, key, value)
