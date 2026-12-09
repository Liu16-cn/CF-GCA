from configs.iemocap_cfgca_abl_a import Config as AblationAConfig


class Config(AblationAConfig):
    """Experiment C: Ablation A recipe + masked contrastive loss (IEMOCAP).

    Keeps the Ablation A baseline recipe (lr=1e-4, dropout=0.05, 8 attention
    heads, step LR, frozen encoders) and re-enables the contrastive branch at
    the paper weight (lambda=0.2). The contrastive pooling is padding-masked
    (``networks.CFGCA._masked_mean``), so this isolates whether a fixed
    contrastive loss adds value on top of the baseline recipe.

    Run:
        cd scripts
        python train.py -cfg ../src/configs/iemocap_cfgca_abl_a_cl.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Re-enable the contrastive branch (paper lambda = 0.2).
        self.use_contrastive_loss = True
        self.contrastive_loss_weight = 0.2
        self.contrastive_temperature = 0.07
        self.similarity_projection_dim = 128
        self.similarity_temperature = 0.1

        # Distinct checkpoint name so results don't collide with ablA.
        self.name = "CF-GCA_IEMOCAP_ablA_CL"

        for key, value in kwargs.items():
            setattr(self, key, value)
