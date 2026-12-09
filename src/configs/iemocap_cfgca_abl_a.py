from configs.iemocap_cv import Config as IEMOCAPCFGCAConfig


class Config(IEMOCAPCFGCAConfig):
    """Ablation A: CF-GCA architecture with the MemoCMT baseline recipe.

    Same ablation as the ESD run: keep the full CF-GCA gated cross-attention
    (including the similarity feedback) but train with the MemoCMT baseline
    hyper-parameters (lr=1e-4, dropout=0.05, 8 attention heads, step LR,
    frozen encoders, no class weights / label smoothing) and no contrastive
    loss. This isolates the architecture effect from the training recipe.

    IEMOCAP protocol matches MemoCMT: 4 classes (ang/hap+exc/sad/neu) and the
    random utterance-level 80/10/10 pkl split (cv_folds=1 -> train/val/test.pkl
    used as-is).

    Run:
        cd scripts
        python train.py -cfg ../src/configs/iemocap_cfgca_abl_a.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # MemoCMT baseline recipe (ablation A overrides)
        self.learning_rate = 1e-4
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.lr_scheduler_type = "step"  # MemoCMT uses step decay
        self.dropout = 0.05
        self.num_attention_head = 8
        self.label_smoothing = 0.0
        self.use_class_weights = False
        self.audio_unfreeze_last_layers = 0  # encoders fully frozen like MemoCMT
        self.num_epochs = 50  # matches the MemoCMT baseline port

        # No contrastive loss: only the gated cross-attention remains.
        self.use_contrastive_loss = False
        self.contrastive_loss_weight = 0.0

        # Model selection consistent with MemoCMT (best val acc, early stop on acc).
        self.early_stopping_monitor = "acc"
        self.early_stopping_patience = 5
        self.save_best_keys = ["loss", "acc"]

        # Distinct checkpoint name so results don't collide with the main run.
        self.name = "CF-GCA_IEMOCAP_ablA"

        for key, value in kwargs.items():
            setattr(self, key, value)
