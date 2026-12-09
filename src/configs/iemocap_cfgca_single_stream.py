from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint control: **single-stream** cross-attention.

    Only the text-guided stream (text queries audio) is kept; the audio-guided
    stream and its parameters are removed entirely. The contrastive loss stays
    active, so the comparison against the dual-stream model isolates the
    contribution of the symmetric architecture rather than that of the
    contrastive objective.

    Set ``stream_mode = "audio_guided"`` for the mirrored control, or
    ``"dual"`` (default) for the full model.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_single_stream.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stream_mode = "text_guided"
        self.name = "CF-GCA_IEMOCAP_SD_singleStream"

        for key, value in kwargs.items():
            setattr(self, key, value)
