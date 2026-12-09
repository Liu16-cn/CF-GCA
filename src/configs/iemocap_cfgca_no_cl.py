from configs.iemocap_cv import Config as IEMOCAPCFGCAConfig


class Config(IEMOCAPCFGCAConfig):
    """Ablation: CF-GCA original IEMOCAP recipe WITHOUT contrastive loss.

    Same as configs/iemocap_cv.py (lr=2e-5, dropout=0.2, 6 heads,
    warmup_cosine, label smoothing, class weights, HuBERT top-layer
    fine-tuning, macro-F1 early stopping, best-acc checkpoint selection) but
    with the contrastive branch disabled. This is the missing cell of the
    recipe x CL ablation on IEMOCAP: it isolates what the masked contrastive
    loss contributes under the IEMOCAP-native recipe (the CF-GCA_IEMOCAP run
    with CL reached 78.88 UW-ACC).

    Run:
        cd scripts
        python train.py -cfg ../src/configs/iemocap_cfgca_no_cl.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Only the contrastive branch is removed; everything else inherits the
        # IEMOCAP-native recipe that produced the 78.88 UW-ACC result.
        self.use_contrastive_loss = False
        self.contrastive_loss_weight = 0.0

        # Distinct checkpoint name so results don't collide with the CL run.
        self.name = "CF-GCA_IEMOCAP_noCL"

        for key, value in kwargs.items():
            setattr(self, key, value)
