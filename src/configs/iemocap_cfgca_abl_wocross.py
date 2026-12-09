from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint ablation: **w/o cross-attention** (per-stream residual + FFN only).

    Cross-modal attention is bypassed (``use_cross_attention = False``), so each
    stream only passes through the gating/residual branch and the FFN. Together
    with the single-stream control (``iemocap_cfgca_single_stream.py``) this
    separates "cross-modal interaction helps" from "the symmetric dual-stream
    wiring helps".

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_abl_wocross.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.use_cross_attention = False
        self.name = "CF-GCA_IEMOCAP_SD_noCross"

        for key, value in kwargs.items():
            setattr(self, key, value)
