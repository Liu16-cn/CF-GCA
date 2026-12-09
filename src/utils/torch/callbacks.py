import logging
import os
import shutil
from abc import ABC, abstractmethod
from typing import Dict


class Callback(ABC):
    @abstractmethod
    def __call__(
        self,
        trainer,  #: TorchTrainer,
        global_step: int,
        global_epoch: int,
        logs: Dict,
        isValPhase: bool = False,
        logger: logging = None,
    ):
        """Abstract method to be implemented by the user.

        Args:
            trainer (trainer.Trainer): trainer.TorchTrainer module
            global_step (int): The global step of the training.
            global_epoch (int): The global epoch of the training.
            logs (Dict): The logs of the training which contains the loss and the metrics. For example:
                                                            {
                                                                "loss": 0.1,
                                                                "accuracy": 0.9
                                                                "some_custom_metric": 0.5
                                                            }
            isValPhase (bool, optional): Whether the callback is called during the validation phase. Defaults to False.
            logger (logging, optional): The logger to be used. Defaults to None.
        """
        pass


class CheckpointsCallback(Callback):
    def __init__(
        self,
        checkpoint_dir: str,
        save_freq: int = 1000,
        max_to_keep: int = 3,
        save_best_val: bool = False,
        save_all_states: bool = False,
        save_best_keys=None,
    ):
        """Callback to save checkpoints during training.

        Args:
            checkpoint_dir (str): Path to the directory where checkpoints will be saved.
            save_freq (int, optional): The frequency at which checkpoints will be saved. Defaults to 1000.
            keep_one_only (bool, optional): Whether to keep only the last checkpoint. Defaults to True.
            save_best_val (bool, optional): Whether to save the best model based on the validation loss. Defaults to False.
            save_all_states (bool, optional): Whether to save all the states of the model. Defaults to False.
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.save_freq = save_freq
        self.max_to_keep = max_to_keep
        self.keep = []

        self.save_best_val = save_best_val
        # Only save checkpoints for these validation metrics; all other keys
        # (classification_loss, contrastive_loss, uw_acc, macro_f1, ...) are
        # skipped to avoid filling the disk with duplicate weights.
        self.save_best_keys = tuple(save_best_keys) if save_best_keys else ("loss", "acc")
        if save_best_val:
            logging.warning(
                "When save_best_val is True, please make sure that you pass the validation data to the trainer.fit() method.\n\
                            Otherwise, the best model will not be saved.\n\
                            The model will save the lowest validation value if the metric starts with 'loss' and the highest value otherwise."
            )
            self.best_val = {}

        self.save_all_states = save_all_states
        self.best_path = ""

    def __call__(
        self,
        trainer,  # trainer.TorchTrainer
        global_step: int,
        global_epoch: int,
        logs: Dict,
        isValPhase: bool = False,
        logger: logging = None,
    ):
        """Abstract method to be implemented by the user.

        Args:
            trainer (trainer.Trainer): trainer.TorchTrainer module
            global_step (int): The global step of the training.
            global_epoch (int): The global epoch of the training.
            logs (Dict): The logs of the training which contains the loss and the metrics. For example:
                                                            {
                                                                "loss": 0.1,
                                                                "accuracy": 0.9
                                                                "some_custom_metric": 0.5
                                                            }
            isValPhase (bool, optional): Whether the callback is called during the validation phase. Defaults to False.
            logger (logging, optional): The logger to be used. Defaults to None.
        """
        if not isValPhase:
            if global_step % self.save_freq == 0:
                logger.info("Saving model at step {}".format(global_step))
                if self.save_all_states:
                    ckpt_path = trainer.save_all_states(
                        self.checkpoint_dir, global_epoch, global_step
                    )
                else:
                    ckpt_path = trainer.save_weights(self.checkpoint_dir, global_step)
                self.keep.append(ckpt_path)
                if len(self.keep) > self.max_to_keep:
                    logger.info(f"Deleting checkpoint {self.keep[0]}")
                    ckpt_to_delete = self.keep.pop(0)
                    os.remove(ckpt_to_delete)

        elif isValPhase and self.save_best_val:
            for k, v in logs.items():
                if k not in self.save_best_keys:
                    continue
                if k not in self.best_val:
                    logger.info(
                        "Model {} improve from inf to {}, Saving model...".format(k, v)
                    )
                    self.best_val[k] = v
                    os.makedirs(
                        os.path.join(self.checkpoint_dir, "best_{}".format(k)),
                        exist_ok=True,
                    )
                    if self.save_all_states:
                        ckpt_path = trainer.save_all_states(
                            os.path.join(self.checkpoint_dir, "best_{}".format(k)), 0, 0
                        )
                    else:
                        ckpt_path = trainer.save_weights(
                            os.path.join(self.checkpoint_dir, "best_{}".format(k)), 0
                        )
                        self.best_path = ckpt_path
                else:
                    # ``loss``, ``classification_loss`` and ``contrastive_loss``
                    # all end with "loss" and are lower-is-better.
                    if k.endswith("loss"):
                        if v < self.best_val[k]:
                            logger.info(
                                "Model {} improve from {} to {}, Saving model...".format(
                                    k, self.best_val[k], v
                                )
                            )
                            self.best_val[k] = v
                            os.makedirs(
                                os.path.join(self.checkpoint_dir, "best_{}".format(k)),
                                exist_ok=True,
                            )
                            if self.save_all_states:
                                ckpt_path = trainer.save_all_states(
                                    os.path.join(
                                        self.checkpoint_dir, "best_{}".format(k)
                                    ),
                                    0,
                                    0,
                                )
                            else:
                                ckpt_path = trainer.save_weights(
                                    os.path.join(
                                        self.checkpoint_dir, "best_{}".format(k)
                                    ),
                                    0,
                                )
                    else:
                        if v > self.best_val[k]:
                            logger.info(
                                "Model {} improve from {} to {}, Saving model...".format(
                                    k, self.best_val[k], v
                                )
                            )
                            self.best_val[k] = v
                            os.makedirs(
                                os.path.join(self.checkpoint_dir, "best_{}".format(k)),
                                exist_ok=True,
                            )
                            if self.save_all_states:
                                ckpt_path = trainer.save_all_states(
                                    os.path.join(
                                        self.checkpoint_dir, "best_{}".format(k)
                                    ),
                                    0,
                                    0,
                                )
                            else:
                                ckpt_path = trainer.save_weights(
                                    os.path.join(
                                        self.checkpoint_dir, "best_{}".format(k)
                                    ),
                                    0,
                                )
                                self.best_path = ckpt_path


class EarlyStoppingCallback(Callback):
    """Stop training when a monitored validation metric stops improving.

    Only active during the validation phase (``isValPhase=True``). Tracks the
    best value of ``monitor`` seen so far and signals the trainer to stop once
    no improvement has been observed for ``patience`` consecutive validation
    passes.

    The stop signal is communicated via ``trainer.stop_training = True``, which
    ``TorchTrainer.fit()`` checks at the end of every epoch. Validation data
    must be passed to ``fit()`` (``eval_data=...``); otherwise this callback
    never fires.
    """

    def __init__(
        self,
        monitor: str = "acc",
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ):
        """Args:
            monitor (str): Validation metric to monitor (must be a key in the
                validation logs, e.g. ``"acc"`` or ``"loss"``).
            patience (int): Number of validation passes with no improvement
                after which training is stopped.
            min_delta (float): Minimum change to qualify as an improvement.
            mode (str): ``"max"`` for higher-is-better metrics (e.g. acc),
                ``"min"`` for lower-is-better metrics (e.g. loss).
        """
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}.")
        self.best = float("-inf") if mode == "max" else float("inf")
        self.wait = 0
        self.stopped_epoch = 0

    def _is_improvement(self, current: float) -> bool:
        if self.mode == "max":
            return current > self.best + self.min_delta
        return current < self.best - self.min_delta

    def __call__(
        self,
        trainer,  # trainer.TorchTrainer
        global_step: int,
        global_epoch: int,
        logs: Dict,
        isValPhase: bool = False,
        logger: logging = None,
    ):
        if not isValPhase:
            return
        if logger is None:
            logger = logging
        if self.monitor not in logs:
            logger.warning(
                f"EarlyStopping: monitor metric '{self.monitor}' not found in "
                f"validation logs (available: {list(logs.keys())}). Skipping."
            )
            return

        current = logs[self.monitor]
        if self._is_improvement(current):
            logger.info(
                f"EarlyStopping: {self.monitor} improved from {self.best:.4f} "
                f"to {current:.4f}, resetting wait counter."
            )
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            logger.info(
                f"EarlyStopping: no improvement in {self.monitor} "
                f"(wait {self.wait}/{self.patience}, best={self.best:.4f}, "
                f"current={current:.4f})."
            )
            if self.wait >= self.patience:
                self.stopped_epoch = global_epoch
                trainer.stop_training = True
                logger.info(
                    f"EarlyStopping: patience {self.patience} exhausted at "
                    f"epoch {global_epoch}; signaling trainer to stop."
                )
