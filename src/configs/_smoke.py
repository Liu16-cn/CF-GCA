from configs.iemocap_cv import Config as BaseConfig


class Config(BaseConfig):
    """Throwaway 1-epoch smoke config — do NOT use for real runs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_epochs = 1
        self.checkpoint_dir = "working/checkpoints/_smoke"
        self.name = "SMOKE"
        for key, value in kwargs.items():
            setattr(self, key, value)
