from configs.base import Config as BaseConfig


class Config(BaseConfig):
    """CF-GCA training config for IEMOCAP (MemoCMT-compatible protocol).

    Uses the existing random utterance-level 80/10/10 pkl split
    (train.pkl / val.pkl / test.pkl from preprocess.py, seed=0) directly,
    matching the MemoCMT baseline protocol, with 4 emotion classes
    (ang=0, hap+exc=1, sad=2, neu=3).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_args()
        for key, value in kwargs.items():
            setattr(self, key, value)

    def add_args(self, **kwargs):
        # Data
        self.data_name = "IEMOCAP"
        self.data_root = "IEMOCAP_preprocessed"  # relative to scripts/
        self.data_valid = "val.pkl"
        # MemoCMT protocol: only 4 classes (hap and exc are merged).
        self.num_classes = 4
        self.text_max_length = 297
        self.audio_max_length = 128000
        # Disable CV: use the random 80/10/10 pkl split as-is (MemoCMT setup).
        self.cv_folds = 1
        # DataLoader: read wav + tokenize on worker processes; keep pinned memory
        # on the transfer path for faster H2D with non_blocking=True.
        self.num_workers = 4
        # Use a larger eval batch (no autograd) to speed up val/test passes.
        self.eval_batch_size = 32
        # Log scalars to TensorBoard / mlflow every N train steps (reduces sync IO).
        self.log_every_steps = 20

        # Model
        self.model_type = "CFGCA"
        self.text_encoder_type = "bert"
        self.text_encoder_dim = 768
        self.audio_encoder_type = "hubert_base"
        self.audio_encoder_dim = 768
        self.fusion_dim = 768
        self.num_attention_head = 6
        self.dropout = 0.2

        # Training
        self.batch_size = 20
        self.num_epochs = 100
        self.learning_rate = 2e-5
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.lr_scheduler_type = "warmup_cosine"  # "step" or "warmup_cosine"
        self.warmup_epochs = 2
        self.lr_min_ratio = 0.01
        self.loss_type = "CrossEntropyLoss"
        self.label_smoothing = 0.1
        self.use_class_weights = True
        self.early_stopping_patience = 8
        self.early_stopping_monitor = "macro_f1"
        self.checkpoint_dir = "working/checkpoints/IEMOCAP"

        # Fine-tuning: keep encoders frozen by default (paper setup), but
        # unfreeze the top 2 HuBERT transformer layers at a small LR to adapt
        # audio features to the emotion task. Set audio_unfreeze_last_layers=0
        # to fully freeze the audio encoder.
        self.text_unfreeze = False
        self.audio_unfreeze = False
        self.audio_unfreeze_last_layers = 2
        self.audio_encoder_lr = 1e-5

        # Contrastive learning (paper: lambda = 0.2)
        self.use_contrastive_loss = True
        self.contrastive_loss_weight = 0.2
        self.contrastive_temperature = 0.07
        self.similarity_projection_dim = 128
        self.similarity_temperature = 0.1

        # Model selection uses the best validation-acc checkpoint (same policy
        # as the ESD / MemoCMT runs); early stopping still monitors macro-F1.
        self.save_best_keys = ["loss", "acc"]

        # Config name (used for checkpoint dirs / CSV labels)
        self.name = "CF-GCA_IEMOCAP"

        for key, value in kwargs.items():
            setattr(self, key, value)
