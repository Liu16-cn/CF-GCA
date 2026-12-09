from configs.iemocap_cv_sd import Config as SDConfig


class Config(SDConfig):
    """CF-GCA with emotion2vec audio features (pre-extracted), session-disjoint.

    Swaps HuBERT for emotion2vec so CF-GCA uses the SAME audio encoder as the
    strongest baseline MIUST. This isolates the architecture comparison:

        MIUST     (emotion2vec + multi-level branched fusion)  = 77.74 UA
        CF-GCA    (emotion2vec + gated cross-attention)        = ?
        MemoCMT   (emotion2vec + plain cross-attention)        = ?  (separate config)

    The dataloader loads ``(T, 768)`` emotion2vec features from
    ``audio_feature_dir`` instead of the waveform; the network's audio encoder
    is an identity passthrough (see models/modules.py / networks.py).

    NOTE: training-time audio-noise augmentation is disabled because noise is
    added to the waveform, not to pre-extracted features. Text augmentation
    would still work, but this config is for the CLEAN comparison with MIUST.

    Run (from scripts/)::

        python train.py -cfg ../src/configs/iemocap_cv_sd_emotion2vec.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_emotion2vec/CF-GCA --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "CF-GCA_IEMOCAP_SD_emotion2vec"

        # Audio: emotion2vec pre-extracted features (768-dim).
        self.audio_encoder_type = "emotion2vec"
        self.audio_encoder_dim = 768
        # Root dir of Session1..5/<Utterance_ID>.npy (relative to scripts/).
        self.audio_feature_dir = "../miust_baseline/emotion2vec_iemocap"
        # emotion2vec sequences are variable length (up to ~1706 frames); the
        # DataLoader pads to the batch max (dynamic), so no fixed max is used.
        self.audio_max_length = None
        # Identity encoder has nothing to unfreeze.
        self.audio_unfreeze = False
        self.audio_unfreeze_last_layers = 0
        # Clean training only: audio-noise augmentation can't be applied to
        # pre-extracted features.
        self.train_aug_enabled = False

        for key, value in kwargs.items():
            setattr(self, key, value)
