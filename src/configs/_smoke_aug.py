from configs.iemocap_cv import Config as BaseConfig


class Config(BaseConfig):
    """Throwaway 1-epoch smoke config for training-time augmentation.

    Random-split path (cv_folds=1), 1 epoch, local machine only.
    Do NOT use for real runs.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_epochs = 1
        # Windows smoke: avoid multiprocess DataLoader hangs; server runs use 4.
        self.num_workers = 0
        self.checkpoint_dir = "working/checkpoints/_smoke"
        self.name = "SMOKE_AUG"
        self.train_aug_enabled = True
        self.train_aug_p_noise = 0.35
        self.train_aug_snr_range = (0.0, 20.0)
        self.train_aug_p_drop = 0.25
        self.train_aug_drop_range = (0.2, 0.8)
        self.train_aug_p_missing = 0.05
        self.train_aug_p_conflict = 0.1  # exercise the conflict path in the smoke
        for key, value in kwargs.items():
            setattr(self, key, value)
