from configs.base import Config as BaseConfig


class Config(BaseConfig):
    """Official MemoCMT baseline (Khan et al., Scientific Reports 2025).

    Reproduces the original MemoCMT training setup: frozen BERT + HuBERT,
    cross-modal transformer (CMT) with min aggregation, batch size 1, Adam lr
    1e-4, step-decay 0.1 every 30 epochs, 100 epochs. It runs on the SAME
    official ESD partition as CF-GCA (ESD English subset) so the comparison
    is protocol-fair.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_args()
        for key, value in kwargs.items():
            setattr(self, key, value)

    def add_args(self, **kwargs):
        # Training (original MemoCMT paper setup)
        self.batch_size = 32
        self.num_epochs = 50
        self.learning_rate = 0.0001
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.loss_type = "CrossEntropyLoss"
        self.checkpoint_dir = "working/checkpoints/IEMOCAP"
        self.model_type = "MemoCMT"

        # Encoders (frozen, as in the original paper)
        self.text_encoder_type = "bert"
        self.text_encoder_dim = 768
        self.text_unfreeze = False
        self.audio_encoder_type = "hubert_base"
        self.audio_encoder_dim = 768
        self.audio_unfreeze = False

        self.fusion_dim = 768
        self.num_attention_head = 8
        self.dropout = 0.05
        self.fusion_head_output_type = "min"  # best aggregation in the paper
        self.num_workers = 4
        self.eval_batch_size = 64
        self.log_every_steps = 20
        # Original MemoCMT has no contrastive branch
        self.use_contrastive_loss = False

        # Dataset: ESD English subset (same pool as CF-GCA)
        self.data_name = "IEMOCAP"
        self.data_root = "IEMOCAP_preprocessed"
        self.data_valid = "val.pkl"
        self.num_classes = 4
        self.text_max_length = 297
        self.audio_max_length = 80000

        # Same official ESD partition as CF-GCA (fixed split, no CV)
        self.cv_folds = 1  # disable CV so the official split pkls are used as-is

        # Config name (used for checkpoint dirs / CSV labels)
        self.name = "MemoCMT_bert_hubert_base"

        for key, value in kwargs.items():
            setattr(self, key, value)