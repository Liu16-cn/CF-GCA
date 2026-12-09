import torch
from torch.nn import CrossEntropyLoss as CELoss
from configs.base import Config


class CrossEntropyLoss(CELoss):
    """Rewrite CrossEntropyLoss to support init with kwargs.

    Supports optional label smoothing (``cfg.label_smoothing``) and class
    weights (``cfg.class_weights``, a list injected by ``scripts/train.py``
    from the training split when ``cfg.use_class_weights`` is enabled).
    """

    def __init__(self, cfg: Config, **kwargs):
        kwargs.setdefault("label_smoothing", getattr(cfg, "label_smoothing", 0.0))
        class_weights = getattr(cfg, "class_weights", None)
        if class_weights is not None:
            kwargs.setdefault(
                "weight", torch.tensor(class_weights, dtype=torch.float32)
            )
        super(CrossEntropyLoss, self).__init__(**kwargs)
        self.cfg = cfg

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return super().forward(input, target)
