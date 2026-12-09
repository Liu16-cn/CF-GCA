from configs.iemocap_cv import Config as IEMOCAPCFGCAConfig


class Config(IEMOCAPCFGCAConfig):
    """CF-GCA on IEMOCAP under a **session-disjoint** (leave-one-session-out) protocol.

    Reviewer/editor request: the utterance-level random 80/10/10 split used for
    the original results does not establish speaker- or session-independent
    performance. This config keeps the exact model and training recipe of
    ``configs/iemocap_cv.py`` and changes only the evaluation protocol:

    * the three preprocessed pkls (train/val/test) are pooled and re-split into
      5 folds formed at the **session** level, so all utterances of a session
      land in the same fold (``Ses01`` .. ``Ses05`` -> exactly one held-out
      session per fold);
    * a stratified validation subset (``--cv_val_ratio``, default 0.1) is carved
      from the fold's *training* sessions only -- early stopping and
      best-checkpoint selection never see the held-out session;
    * the reported test metrics of a fold come from the held-out session only,
      and the paper-level number is the mean ± std **over folds**.

    Run (from ``scripts/``)::

        python train.py -cfg ../src/configs/iemocap_cv_sd.py --seeds 0,1,2,3,4

    Use ``--cv_group_by speaker`` for leave-one-speaker-out instead (10 folds,
    pass ``--k_folds 10``), and ``--cv_group_by label`` to reproduce the
    utterance-level stratified split for an ablation of the protocol itself.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 5 = one fold per IEMOCAP session -> leave-one-session-out.
        self.cv_folds = 5
        self.cv_group_by = "session"
        # Distinct checkpoint name so results never collide with the random-split run.
        self.name = "CF-GCA_IEMOCAP_SD5"

        for key, value in kwargs.items():
            setattr(self, key, value)
