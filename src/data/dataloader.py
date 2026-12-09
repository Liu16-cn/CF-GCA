import os
import pickle
import re
from typing import Tuple, Union
import logging
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertTokenizer,
    RobertaTokenizer,
)
import torchaudio

from models.networks import CFGCA
from configs.base import Config
from torchvggish.vggish_input import waveform_to_examples
from tqdm.auto import tqdm
import pickle
import librosa
from utils.splits import (
    speaker_kfold_indices,
    stratified_kfold_indices,
    stratified_train_val_split,
)
from utils.grouping import extract_speaker_id  # noqa: F401  (re-exported for compatibility)
from utils.grouping import resolve_group_extractor
from utils.train_aug import build_train_augmenter


class BaseDataset(Dataset):
    def __init__(
        self,
        cfg: Config,
        data_mode: str = "train.pkl",
        encoder_model: Union[CFGCA, None] = None,
        data_list: Union[list, None] = None,
        audio_transform: Union[callable, None] = None,
        text_transform: Union[callable, None] = None,
        augmenter=None,
    ):
        """Dataset for IEMOCAP

        Args:
            path (str, optional): Path to data.pkl. Defaults to "path/to/data.pkl".
            encoder_model (_4M_SER, optional): if want to pre-encoder dataset
            audio_transform (callable, optional): applied to the (padded) waveform
                tensor after loading; used by the robustness harness to inject
                noise without writing new wav files.
            text_transform (callable, optional): applied to the raw transcript
                string before tokenization; used to simulate incomplete text.
            augmenter (TrainAugmenter, optional): stochastic training-time
                degradation (noise / word-drop / missing text / conflict swap).
                Only attach it to the *training* dataset; validation and test
                datasets must stay clean. Incompatible with ``encoder_model``
                (pre-encoded features cannot be perturbed).
        """
        super(BaseDataset, self).__init__()

        self.audio_transform = audio_transform
        self.text_transform = text_transform
        self.augmenter = augmenter

        if data_list is None:
            with open(os.path.join(cfg.data_root, data_mode), "rb") as train_file:
                self.data_list = pickle.load(train_file)
        else:
            self.data_list = data_list

        if cfg.text_encoder_type == "bert":
            self.tokenizer = BertTokenizer.from_pretrained(
                os.environ.get("CF_GCA_BERT_PATH", "bert-base-uncased")
            )
        else:
            raise NotImplementedError(
                "Tokenizer {} is not implemented".format(cfg.text_encoder_type)
            )

        self.audio_max_length = cfg.audio_max_length
        self.text_max_length = cfg.text_max_length
        if cfg.batch_size == 1:
            self.audio_max_length = None
            self.text_max_length = None

        self.audio_encoder_type = cfg.audio_encoder_type
        # emotion2vec: pre-extracted (T, 768) features loaded from disk instead
        # of the waveform. ``audio_feature_dir`` points at the feature root.
        self.use_precomputed_audio = (cfg.audio_encoder_type == "emotion2vec")
        self.audio_feature_dir = getattr(cfg, "audio_feature_dir", None)

        self.encode_data = False
        self.list_encode_audio_data = []
        self.list_encode_text_data = []
        if encoder_model is not None:
            if augmenter is not None:
                raise ValueError(
                    "augmenter cannot be combined with encoder_model: pre-encoded "
                    "features cannot be perturbed after the fact."
                )
            self._encode_data(encoder_model)
            self.encode_data = True

    def _encode_data(self, encoder):
        logging.info("Encoding data for training...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder.train()
        encoder.to(device)
        for index in tqdm(range(len(self.data_list))):
            audio_path, text, _ = self.data_list[index]

            samples = self.__paudio__(audio_path)
            audio_embedding = (
                encoder.encode_audio(samples.unsqueeze(0).to(device))
                .squeeze(0)
                .detach()
                .cpu()
            )
            self.list_encode_audio_data.append(audio_embedding)

            input_ids = self.__ptext__(text)
            text_embedding = (
                encoder.encode_text(input_ids.unsqueeze(0).to(device))
                .squeeze(0)
                .detach()
                .cpu()
            )
            self.list_encode_text_data.append(text_embedding)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        audio_path, text, label = self.data_list[index]
        if self.encode_data:
            # Pre-encoded features cannot be perturbed after the fact.
            input_audio = self.list_encode_audio_data[index]
            input_text = self.list_encode_text_data[index]
        else:
            audio_tf = self.audio_transform
            text_tf = self.text_transform
            if self.augmenter is not None:
                worker_info = torch.utils.data.get_worker_info()
                worker_id = worker_info.id if worker_info is not None else 0
                audio_path, text, aug_audio_tf, aug_text_tf = self.augmenter.perturb(
                    index, audio_path, text, label, worker_id=worker_id
                )
                if aug_audio_tf is not None:
                    if audio_tf is None:
                        audio_tf = aug_audio_tf
                    else:
                        def audio_tf(wave, _first=audio_tf, _second=aug_audio_tf):
                            return _second(_first(wave))
                if aug_text_tf is not None:
                    if text_tf is None:
                        text_tf = aug_text_tf
                    else:
                        def text_tf(t, _first=text_tf, _second=aug_text_tf):
                            return _second(_first(t))
            if self.use_precomputed_audio:
                input_audio = self.__paudio_precomputed__(audio_path)
            else:
                input_audio = self.__paudio__(audio_path)
            if audio_tf is not None:
                input_audio = audio_tf(input_audio)
            if text_tf is not None:
                text = text_tf(text)
            input_text = self.__ptext__(text)
        label = self.__plabel__(label)

        return input_text, input_audio, label

    def __paudio__(self, file_path: int) -> torch.Tensor:
        # Load at target sample rate directly to save memory and avoid
        # huge intermediate buffers when source sr != target sr (e.g. 44100).
        target_sr = 16000
        samples, sr = sf.read(file_path, dtype="float32", always_2d=True)
        # shape: (samples, channels) -> take first channel and resample if needed
        samples = samples[:, 0]
        samples = torch.from_numpy(samples)
        if sr != target_sr:
            samples = torchaudio.functional.resample(samples, sr, target_sr)

        # Pad / truncate AFTER resampling so length matches target sr
        if self.audio_max_length is not None:
            if samples.shape[0] < self.audio_max_length:
                samples = torch.nn.functional.pad(
                    samples, (0, self.audio_max_length - samples.shape[0])
                )
            else:
                samples = samples[: self.audio_max_length]

        return samples

    def __paudio_precomputed__(self, file_path: str) -> torch.Tensor:
        """Load pre-extracted emotion2vec features ``(T, 768)`` for one utterance.

        The feature file is ``<audio_feature_dir>/Session<s>/<Utterance_ID>.npy``,
        where the session / utterance id are parsed from the wav path with the
        same regexes as ``utils.grouping``. Length ``T`` is variable; the
        DataLoader pads to the batch maximum via ``emotion2vec_collate_fn``.
        """
        if self.audio_feature_dir is None:
            raise ValueError(
                "audio_encoder_type='emotion2vec' requires cfg.audio_feature_dir "
                "(root dir containing Session1..5/<Utterance_ID>.npy)."
            )
        from utils.grouping import extract_iemocap_session

        sess = extract_iemocap_session(file_path)  # "Ses01" .. "Ses05"
        session_num = int(sess[-2:])
        uid = os.path.basename(str(file_path).replace("\\", "/"))
        if uid.endswith(".wav"):
            uid = uid[:-4]

        feat_path = os.path.join(
            self.audio_feature_dir, "Session{}".format(session_num), "{}.npy".format(uid)
        )
        feat = np.load(feat_path).astype("float32")  # (T, 768)
        return torch.from_numpy(feat)

    def _text_preprocessing(self, text):
        """
        - Remove entity mentions (eg. '@united')
        - Correct errors (eg. '&amp;' to '&')
        @param    text (str): a string to be processed.
        @return   text (Str): the processed string.
        """
        # Remove '@name'
        text = re.sub(r"[\(\[].*?[\)\]]", "", text)

        # Replace '&amp;' with '&'
        text = re.sub(" +", " ", text).strip()

        # Normalize and clean up text; order matters!
        try:
            text = " ".join(text.split())  # clean up whitespaces
        except:
            text = "NULL"

        # Convert empty string to NULL
        if not text.strip():
            text = "NULL"

        return text

    def __ptext__(self, text: str) -> torch.Tensor:
        text = self._text_preprocessing(text)
        input_ids = self.tokenizer.encode(text, add_special_tokens=True)
        if self.text_max_length is not None and len(input_ids) < self.text_max_length:
            input_ids = np.pad(
                input_ids,
                (0, self.text_max_length - len(input_ids)),
                "constant",
                constant_values=self.tokenizer.pad_token_id,
            )
        elif self.text_max_length is not None:
            input_ids = input_ids[: self.text_max_length]
        return torch.from_numpy(np.asarray(input_ids))

    def __plabel__(self, label: int) -> torch.Tensor:
        return torch.tensor(label)

    def __len__(self):
        return len(self.data_list)


def emotion2vec_collate_fn(batch):
    """Pad variable-length emotion2vec features to the batch maximum.

    Text is already fixed-length (``text_max_length``); audio is ``(T_i, 768)``
    with variable ``T_i``. Pads audio with zeros to ``max_i T_i`` so batches are
    rectangular, matching MIUST's dynamic padding (no global 1706-frame padding).
    """
    texts, audios, labels = zip(*batch)
    texts = torch.stack(texts)
    labels = torch.stack(labels)
    max_a = max(a.shape[0] for a in audios)
    bsz = len(audios)
    dim = audios[0].shape[1]
    padded = torch.zeros(bsz, max_a, dim, dtype=audios[0].dtype)
    for i, a in enumerate(audios):
        padded[i, : a.shape[0]] = a
    return texts, padded, labels


def build_train_test_dataset(cfg: Config, encoder_model: Union[CFGCA, None] = None):
    """Build the ``(train, val)`` DataLoaders from the preprocessed pkl files.

    The second loader is **not** necessarily a test set: it loads whichever pkl
    ``cfg.data_valid`` points at (``val.pkl`` by default). It is used for
    validation / best-checkpoint selection during training; pass
    ``cfg.data_valid = "test.pkl"`` only when you explicitly want to evaluate a
    held-out split (e.g. inside ``scripts/eval.py``).

    Returns:
        (train_loader, val_loader)
    """
    DATASET_MAP = {
        "IEMOCAP": BaseDataset,
        "ESD": BaseDataset,
        "MELD": BaseDataset
    }

    dataset = DATASET_MAP.get(cfg.data_name, None)
    if dataset is None:
        raise NotImplementedError(
            "Dataset {} is not implemented, list of available datasets: {}".format(
                cfg.data_name, DATASET_MAP.keys()
            )
        )
    if cfg.data_name in ["IEMOCAP_MSER", "MELD_MSER"]:
        return dataset(cfg)

    train_data = dataset(
        cfg,
        data_mode="train.pkl",
        encoder_model=encoder_model,
    )
    # Training-time degradation augmentation (Route A): training split only,
    # and never on pre-encoded features.
    if encoder_model is None:
        train_data.augmenter = build_train_augmenter(
            cfg, train_data.data_list, seed=getattr(cfg, "train_aug_seed", 0)
        )

    if encoder_model is not None:
        encoder_model.eval()
    val_set = cfg.data_valid if cfg.data_valid is not None else "val.pkl"
    val_data = dataset(
        cfg,
        data_mode=val_set,
        encoder_model=encoder_model,
    )

    persistent_workers = cfg.num_workers > 0
    collate_fn = emotion2vec_collate_fn if cfg.audio_encoder_type == "emotion2vec" else None
    train_dataloader = DataLoader(
        train_data,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
        collate_fn=collate_fn,
    )
    test_batch_size = getattr(cfg, "eval_batch_size", cfg.batch_size)
    val_dataloader = DataLoader(
        val_data,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
        collate_fn=collate_fn,
    )
    return (train_dataloader, val_dataloader)


def load_all_samples(cfg: Config, pkl_names=("train.pkl", "val.pkl", "test.pkl")):
    """Load and concatenate all preprocessed sample lists for K-fold CV.

    Each pkl is a list of (audio_path, text, label) tuples.
    """
    samples = []
    for pkl_name in pkl_names:
        pkl_path = os.path.join(cfg.data_root, pkl_name)
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        samples.extend(data)
    return samples


def cv_test_indices(cfg: Config, n_folds: int, fold_idx: int, fold_seed: int = 0,
                    group_by: Union[str, None] = None, samples: list = None):
    """Return the test indices of ``fold_idx`` plus the fold's grouping info.

    ``group_by`` (or ``cfg.cv_group_by`` when omitted) selects the split type:

    * ``None`` / ``"label"`` -- stratified by emotion label (utterance-level,
      **not** speaker independent; only use it for explicitly random-split
      experiments).
    * ``"session"`` -- folds are whole IEMOCAP sessions (leave-one-session-out
      when ``n_folds == 5``); this is the community-standard protocol.
    * ``"speaker"`` -- folds are whole speakers (leave-one-speaker-out).
    * ``"auto"`` -- session for IEMOCAP, speaker for ESD.

    Returns ``(test_idx, info)`` where ``info`` records the canonical grouping
    and the held-out group ids (empty for label-stratified splits).
    """
    if samples is None:
        samples = load_all_samples(cfg)
    labels = [s[2] for s in samples]

    if group_by is None:
        group_by = getattr(cfg, "cv_group_by", None)
    group_name, group_extractor = resolve_group_extractor(cfg.data_name, group_by)

    if group_extractor is None:
        test_splits = stratified_kfold_indices(labels, n_folds, fold_seed)
        info = {"group_by": "label", "held_out": []}
    else:
        groups = [group_extractor(s[0]) for s in samples]
        test_splits = speaker_kfold_indices(groups, n_folds, fold_seed)
        held_out = sorted({groups[int(i)] for i in test_splits[fold_idx]})
        info = {"group_by": group_name, "held_out": held_out}

    info["n_folds"] = n_folds
    info["fold_idx"] = fold_idx
    info["n_samples"] = len(samples)
    return test_splits[fold_idx], info


def build_cv_fold_datasets(
    cfg: Config,
    fold_idx: int,
    n_folds: int,
    fold_seed: int = 0,
    val_ratio: float = 0.1,
    encoder_model: Union[CFGCA, None] = None,
    group_by: Union[str, None] = None,
):
    """Build (train, val, test) DataLoaders for one fold of K-fold CV.

    All preprocessed samples (train+val+test pkls) are pooled and re-split into
    ``n_folds`` folds; the fold's test part is held out, and a small stratified
    validation subset is carved from the fold's training part for
    best-checkpoint selection (no held-out evaluation data is ever used for
    model selection).

    Folds are formed at the session or speaker level when ``group_by`` /
    ``cfg.cv_group_by`` requests it, so no session / speaker appears in both the
    training and test partitions of a fold. With ``n_folds == 5`` on IEMOCAP
    this is exactly leave-one-session-out.
    """
    samples = load_all_samples(cfg)
    labels = [s[2] for s in samples]
    test_idx, info = cv_test_indices(
        cfg, n_folds, fold_idx, fold_seed=fold_seed, group_by=group_by, samples=samples
    )

    test_idx_set = set(int(i) for i in test_idx)
    train_idx_all = np.array([i for i in range(len(samples)) if i not in test_idx_set])

    train_labels = np.asarray(labels)[train_idx_all]
    tr_idx, val_idx = stratified_train_val_split(
        train_labels, val_ratio, seed=fold_seed + 1000 + fold_idx
    )
    tr_idx = train_idx_all[tr_idx]
    val_idx = train_idx_all[val_idx]

    logging.info(
        "Fold {}/{}: group_by={} held_out={} | train={} val={} test={}".format(
            fold_idx + 1,
            n_folds,
            info["group_by"],
            info["held_out"] if info["held_out"] else "-",
            len(tr_idx),
            len(val_idx),
            len(test_idx),
        )
    )

    train_ds = BaseDataset(
        cfg, data_list=[samples[int(i)] for i in tr_idx], encoder_model=encoder_model
    )
    # Training-time degradation augmentation (Route A): fold training split only.
    if encoder_model is None:
        train_ds.augmenter = build_train_augmenter(
            cfg, train_ds.data_list, seed=getattr(cfg, "train_aug_seed", 0)
        )
    val_ds = BaseDataset(
        cfg, data_list=[samples[int(i)] for i in val_idx], encoder_model=encoder_model
    )
    test_ds = BaseDataset(
        cfg, data_list=[samples[int(i)] for i in test_idx], encoder_model=encoder_model
    )

    persistent_workers = cfg.num_workers > 0
    collate_fn = emotion2vec_collate_fn if cfg.audio_encoder_type == "emotion2vec" else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
        collate_fn=collate_fn,
    )
    test_batch_size = getattr(cfg, "eval_batch_size", cfg.batch_size)
    val_loader = DataLoader(
        val_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=4 if persistent_workers else None,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader
