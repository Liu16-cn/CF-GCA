from configs.memocmt import Config as MemoCMTConfig


class Config(MemoCMTConfig):
    """MemoCMT with emotion2vec audio features, session-disjoint.

    Control for the architecture comparison: same audio encoder (emotion2vec)
    as MIUST and as CF-GCA-emotion2vec, but MemoCMT's plain cross-attention
    fusion. Together the three runs answer whether the fusion architecture
    matters once the audio encoder is held constant:

        MIUST   (emotion2vec, branched fusion)   = 77.74 UA
        MemoCMT (emotion2vec, cross-attention)   = ?
        CF-GCA  (emotion2vec, gated attention)   = ?

    Run (from scripts/)::

        python train.py -cfg ../src/configs/memocmt_sd_emotion2vec.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_emotion2vec/MemoCMT --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cv_folds = 5
        self.cv_group_by = "session"
        self.name = "MemoCMT_IEMOCAP_SD_emotion2vec"

        self.audio_encoder_type = "emotion2vec"
        self.audio_encoder_dim = 768
        self.audio_feature_dir = "../miust_baseline/emotion2vec_iemocap"
        self.audio_max_length = None  # dynamic padding to batch max
        self.audio_unfreeze = False
        self.train_aug_enabled = False

        for key, value in kwargs.items():
            setattr(self, key, value)
