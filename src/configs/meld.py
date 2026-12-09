from configs.base import Config as BaseConfig


class Config(BaseConfig):
    """CF-GCA training config for MELD (official train/dev/test split).

    MELD uses the official split (not K-fold CV), per the paper. The current
    MELD_preprocessed data is 7-class (anger, disgust, fear, joy, neutral,
    sadness, surprise), preprocessed with --all_classes; classes.json stores
    the label->index mapping used by eval.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_args()
        for key, value in kwargs.items():
            setattr(self, key, value)

    def add_args(self, **kwargs):
        # Data
        self.data_name = "MELD"
        self.data_root = "MELD_preprocessed"  # relative to scripts/
        self.data_valid = "val.pkl"
        self.num_classes = 7
        self.text_max_length = 297
        self.audio_max_length = 128000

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
        self.dropout = 0.05

        # Training
        self.batch_size = 16
        self.num_epochs = 100
        self.learning_rate = 1e-5
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.loss_type = "CrossEntropyLoss"
        self.checkpoint_dir = "working/checkpoints/MELD"

        # Contrastive learning (paper: lambda = 0.2)
        self.use_contrastive_loss = True
        self.contrastive_loss_weight = 0.2
        self.contrastive_temperature = 0.07
        self.similarity_projection_dim = 128
        self.similarity_temperature = 0.1

        # Config name (used for checkpoint dirs / CSV labels)
        self.name = "CF-GCA_MELD"

        for key, value in kwargs.items():
            setattr(self, key, value)
