from configs.base import Config as BaseConfig


class Config(BaseConfig):
    """CF-GCA training config for ESD (official ESD partition)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_args()
        for key, value in kwargs.items():
            setattr(self, key, value)

    def add_args(self, **kwargs):
        # Data
        self.data_name = "ESD"
        self.data_root = "ESD_preprocessed"  # relative to scripts/
        self.data_valid = "val.pkl"
        self.num_classes = 5  # ang/hap/sad/neu/sur
        self.text_max_length = 297
        # ESD audio @ 16kHz: median 2.6s, p99 4.7s, max 6.7s. 80000 samples = 5s
        # covers > p99 with margin; 128000 (8s) wastes ~40% compute & memory.
        self.audio_max_length = 80000

        # Model
        self.model_type = "CFGCA"
        self.text_encoder_type = "bert"
        self.text_encoder_dim = 768
        self.text_unfreeze = False
        self.audio_encoder_type = "hubert_base"
        self.audio_encoder_dim = 768
        self.audio_unfreeze = False
        self.fusion_dim = 768
        self.num_attention_head = 6
        self.dropout = 0.2

        # Training
        # batch_size=128 OOMs at HuBERT's feature_extractor GroupNorm
        # (6.25 GiB allocation per forward). The activation memory of
        # wav2vec2/HuBERT feature extractor scales linearly with
        # batch_size * audio_max_length; ~48 fits 24 GiB with AMP and
        # grad_clip. Increase cautiously if GPU has more headroom.
        self.batch_size = 32
        self.num_epochs = 50
        self.learning_rate = 2e-5
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.loss_type = "CrossEntropyLoss"
        self.checkpoint_dir = "working/checkpoints/ESD"

        # DataLoader: ESD wavs are short (median 2.6s) so workers can
        # prefetch aggressively without much RAM cost.
        self.num_workers = 4
        self.eval_batch_size = 16
        self.log_every_steps = 20

        # Contrastive learning (paper: lambda = 0.2)
        self.use_contrastive_loss = True
        self.contrastive_loss_weight = 0.2
        self.contrastive_temperature = 0.07
        self.similarity_projection_dim = 128
        self.similarity_temperature = 0.1

        # Official ESD partition (fixed train/eval/test split, no k-fold CV):
        # per speaker and emotion, first 20 utterances = evaluation set,
        # next 30 = test set, remaining 300 = training set (Zhou et al., 2022).
        self.cv_folds = 1  # disable CV so the official split pkls are used as-is

        # Config name (used for checkpoint dirs / CSV labels)
        self.name = "CF-GCA_ESD"

        for key, value in kwargs.items():
            setattr(self, key, value)
