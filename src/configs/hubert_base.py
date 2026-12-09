from configs.base import Config as BaseConfig


class Config(BaseConfig):
    # Base
    def __init__(self, **kwargs):
        super(Config, self).__init__(**kwargs)
        self.add_args()
        for key, value in kwargs.items():
            setattr(self, key, value)

    def add_args(self, **kwargs):
        self.batch_size = 32
        self.num_epochs = 100

        self.loss_type = "CrossEntropyLoss"

        self.checkpoint_dir = "working/checkpoints/MELD"

        self.model_type = "CFGCA"

        self.text_encoder_type = "bert"  # [bert, roberta]
        self.text_encoder_dim = 768
        self.text_unfreeze = False

        self.audio_encoder_type = "hubert_base"
        self.audio_encoder_dim = 768
        self.audio_unfreeze = False

        self.fusion_dim: int = 768

        # Contrastive Learning
        self.use_contrastive_loss = True
        self.contrastive_loss_weight = 0.1
        self.contrastive_temperature = 0.07
        self.contrastive_projection_dim = 256

        # Dataset
        self.data_name: str = "MELD"
        self.data_root: str = "MELD_preprocessed"
        self.data_valid: str = "val.pkl"
        # MELD ships its own train/dev/test split -> no cross-validation.
        self.cv_folds: int = 1
        self.text_max_length: int = 297
        self.audio_max_length: int = 128000  # 160220

        # Official MELD 7-class setup (anger, disgust, fear, joy, neutral,
        # sadness, surprise). Requires preprocessing with --all_classes, which
        # saves the label->index mapping to classes.json.
        self.num_classes: int = 7

        # Config name
        self.name = (
            f"CF-GCA_{self.text_encoder_type}_{self.audio_encoder_type}"
        )

        for key, value in kwargs.items():
            setattr(self, key, value)
