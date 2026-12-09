from configs.memocmt import Config as MemoCMTConfig


class Config(MemoCMTConfig):
    """MemoCMT baseline on IEMOCAP under the same protocol as CF-GCA.

    Same MemoCMT recipe as the ESD baseline port (lr=1e-4, dropout=0.05,
    8 attention heads, frozen BERT + HuBERT, min aggregation) with IEMOCAP
    data settings: 4 classes (ang/hap+exc/sad/neu), batch 20 (fits 12 GB with
    8 s audio), 50 epochs, and the random utterance-level 80/10/10 pkl split
    (cv_folds=1 -> train/val/test.pkl used as-is).

    Run:
        cd scripts
        python train.py -cfg ../src/configs/iemocap_memocmt.py --seeds 0,1,2,3,4
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # IEMOCAP data settings (same pool as CF-GCA)
        self.data_name = "IEMOCAP"
        self.data_root = "IEMOCAP_preprocessed"
        self.data_valid = "val.pkl"
        self.num_classes = 4
        self.text_max_length = 297
        self.audio_max_length = 128000

        # Batch 20 fits the 12 GB GPU for 8 s audio (same as CF-GCA IEMOCAP).
        self.batch_size = 20
        self.eval_batch_size = 32
        self.num_epochs = 100
        self.early_stopping_patience = 8
        # Random 80/10/10 pkl split, no CV.
        self.cv_folds = 1
        self.checkpoint_dir = "working/checkpoints/IEMOCAP"

        # Distinct checkpoint name so results don't collide with ESD.
        self.name = "MemoCMT_IEMOCAP"

        for key, value in kwargs.items():
            setattr(self, key, value)
