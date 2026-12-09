from configs.iemocap_cv_sd import Config as IEMOCAPSDConfig


class Config(IEMOCAPSDConfig):
    """Session-disjoint ablation A: CF-GCA **architecture** with the MemoCMT recipe.

    This is the architecture-vs-recipe control. It keeps the gated cross-attention
    and the similarity feedback of CF-GCA but trains with the MemoCMT baseline
    hyper-parameters (lr 1e-4, dropout 0.05, 8 heads, step LR, frozen encoders,
    no class weights / label smoothing, 50 epochs) and no contrastive loss.
    Comparing it against ``SD_main/MemoCMT`` under the *same* session-disjoint
    folds answers "does the architecture itself help, once the training recipe is
    held fixed?".

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cfgca_abl_a_sd.py --seeds 0 \
            --cv_dir working/checkpoints/IEMOCAP/SD_main/CF-GCA_ablA --skip_existing
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # MemoCMT baseline recipe
        self.learning_rate = 1e-4
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.lr_scheduler_type = "step"
        self.dropout = 0.05
        self.num_attention_head = 8
        self.label_smoothing = 0.0
        self.use_class_weights = False
        self.audio_unfreeze_last_layers = 0
        self.num_epochs = 50

        # No contrastive loss, exactly like MemoCMT
        self.use_contrastive_loss = False
        self.contrastive_loss_weight = 0.0

        # Model selection consistent with the MemoCMT runs
        self.early_stopping_monitor = "acc"
        self.early_stopping_patience = 5
        self.save_best_keys = ["loss", "acc"]

        self.name = "CF-GCA_IEMOCAP_SD_ablA"

        for key, value in kwargs.items():
            setattr(self, key, value)
