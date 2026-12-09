from configs.iemocap_cv import Config as IEMOCAPCFGCAConfig


class Config(IEMOCAPCFGCAConfig):
    """CF-GCA tuned for IEMOCAP (4-class, MemoCMT-compatible split).

    Keeps the full CF-GCA gated cross-attention with the masked contrastive
    loss, but adopts the IEMOCAP-appropriate training recipe. The MemoCMT
    recipe (lr=1e-4, dropout=0.05, step LR) was tuned for ESD and overfits
    fast on IEMOCAP (train acc ~95% by epoch 12 while val acc plateaus at
    ~75%). This config counters that with a slower warmup+cosine LR, higher
    dropout, label smoothing, inverse-frequency class weights, and light
    HuBERT top-layer fine-tuning.

    Relative to the repo's original IEMOCAP recipe (configs/iemocap_cv.py)
    the only deliberate change is a slightly higher learning rate
    (2e-5 -> 5e-5); everything else inherits the original IEMOCAP settings.

    Run:
        cd scripts
        python train.py -cfg ../src/configs/iemocap_cfgca_tuned.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Middle ground between the original IEMOCAP recipe (2e-5) and the
        # MemoCMT recipe (1e-4) that overfit by epoch 8-14.
        self.learning_rate = 5e-5

        # Distinct checkpoint name so results don't collide with other runs.
        self.name = "CF-GCA_IEMOCAP_tuned"

        for key, value in kwargs.items():
            setattr(self, key, value)
