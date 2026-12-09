from configs.esd_cv import Config as ESDCFGCAConfig


class Config(ESDCFGCAConfig):
    """Ablation A: CF-GCA architecture with the MemoCMT baseline recipe.

    Keeps the full CF-GCA gated cross-attention (including the similarity
    feedback) but trains it with the exact MemoCMT baseline hyper-parameters:
    lr=1e-4, dropout=0.05, 8 attention heads, and no contrastive loss.
    This isolates the architecture effect from the training recipe.

    Run:
        cd scripts
        python train.py -cfg ../src/configs/esd_cfgca_abl_a.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # MemoCMT baseline recipe (ablation A overrides)
        self.learning_rate = 1e-4
        self.learning_rate_step_size = 30
        self.learning_rate_gamma = 0.1
        self.dropout = 0.05
        self.num_attention_head = 8

        # No contrastive loss: only the gated cross-attention remains.
        self.use_contrastive_loss = False
        self.contrastive_loss_weight = 0.0

        # Distinct checkpoint name so results don't collide with the main run.
        self.name = "CF-GCA_ESD_ablA"

        for key, value in kwargs.items():
            setattr(self, key, value)
