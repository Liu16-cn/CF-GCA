import math

from torch import nn, optim
from configs.base import Config
from typing import Union


def _param_groups(cfg: Config, network: nn.Module) -> list:
    """Split trainable params into groups so the audio encoder can use its own LR.

    When ``cfg.audio_encoder_lr`` is set (e.g. fine-tuning HuBERT top layers at
    a smaller learning rate than the fusion/classification head), HuBERT params
    get a separate group; otherwise a single group is returned.
    """
    audio_lr = getattr(cfg, "audio_encoder_lr", None)
    audio_encoder = getattr(network, "audio_encoder", None)
    if audio_lr is None or audio_encoder is None:
        return [p for p in network.parameters() if p.requires_grad]

    audio_param_ids = {id(p) for p in audio_encoder.parameters()}
    head_params = [
        p
        for p in network.parameters()
        if p.requires_grad and id(p) not in audio_param_ids
    ]
    audio_params = [
        p for p in network.parameters() if p.requires_grad and id(p) in audio_param_ids
    ]

    groups = []
    if head_params:
        groups.append({"params": head_params})
    if audio_params:
        groups.append({"params": audio_params, "lr": audio_lr})
    return groups


def adamw(cfg: Config, network: nn.Module) -> optim.AdamW:
    return optim.AdamW(
        params=_param_groups(cfg, network),
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta_1, cfg.adam_beta_2),
        eps=cfg.adam_eps,
        weight_decay=0.01,
    )


def adam(cfg: Config, network: nn.Module) -> optim.Adam:
    return optim.Adam(
        params=_param_groups(cfg, network),
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta_1, cfg.adam_beta_2),
        eps=cfg.adam_eps,
        weight_decay=cfg.adam_weight_decay,
    )


def sgd(cfg: Config, network: nn.Module) -> optim.SGD:
    return optim.SGD(
        params=_param_groups(cfg, network),
        lr=cfg.learning_rate,
        momentum=cfg.momemtum,
        weight_decay=cfg.sdg_weight_decay,
    )


class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing, stepped once per epoch.

    ``TorchTrainer`` steps its scheduler once after every epoch, so this
    scheduler counts epochs (not batches). Every param group's LR is scaled by
    the same factor relative to its own base LR, which keeps a separate
    (smaller) ``audio_encoder_lr`` group working correctly.
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        total_epochs: int,
        warmup_epochs: int = 2,
        min_lr_ratio: float = 0.01,
    ):
        self.optimizer = optimizer
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = max(0, int(warmup_epochs))
        if self.total_epochs > 1:
            self.warmup_epochs = min(self.warmup_epochs, self.total_epochs - 1)
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self._epoch = 0

    def step(self):
        self._epoch += 1
        if self.warmup_epochs > 0 and self._epoch <= self.warmup_epochs:
            factor = self._epoch / self.warmup_epochs
        else:
            progress = (self._epoch - self.warmup_epochs) / (
                self.total_epochs - self.warmup_epochs
            )
            progress = min(1.0, progress)
            factor = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor


def get_optim(cfg: Config, network: nn.Module) -> Union[optim.SGD, optim.Adam]:
    optim_fn = {
        "SGD": sgd,
        "Adam": adam,
        "AdamW": adamw,
    }
    assert cfg.optimizer_type in optim_fn.keys(), (
        "Invalid optimizer_type. The valid optim is ["
        + " ".join(list(optim_fn.keys()))
        + "]"
    )

    return optim_fn[cfg.optimizer_type](cfg, network)
