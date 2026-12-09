import datetime
import logging
import os
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import mlflow
import torch
import tqdm
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary

from . import optimizers
from .callbacks import Callback
from utils import metrics as metric_utils

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


class TorchTrainer(ABC, nn.Module):
    def __init__(self, log_dir: str = "logs"):
        super().__init__()
        self.log_dir = log_dir
        self.global_step = 0
        self.start_epoch = 1
        self.tb_writer = None  # created in fit(); writes TensorBoard events
        # Per-sample predictions accumulated by ``test_step`` and consumed by
        # ``_run_eval_loop`` to compute full-split metrics.
        self._val_labels: List[int] = []
        self._val_preds: List[int] = []

    def predict(
        self, inputs: Union[torch.Tensor, Dict, List]
    ) -> Union[torch.Tensor, Dict, List]:
        """

        Args:
            inputs (Union[torch.Tensor, Dict, List]): Inputs to the model

        Returns:
            Union[torch.Tensor, Dict, List]: Predictions
        """
        # Set model to eval mode
        self.eval()
        # Forward pass
        return self.forward(inputs)

    def train_epoch(
        self,
        step: int,
        epoch: int,
        train_data: Iterable,
        eval_data: Iterable = None,
        logger: logging.Logger = None,
        callbacks: List[Callback] = None,
    ):
        """Performs one epoch of training and validation.

        Optimized logging scheme:
        - train_step returns CUDA tensors (no .item() / CPU sync) plus ``_n`` count.
        - Running weighted sums are kept on GPU; only every ``log_every`` batches do we
          convert a running average to CPU scalars for tqdm / TensorBoard / mlflow.
        - Callbacks receive the latest logged scalars to avoid per-batch sync.
        """
        self.network.train()
        if logger is None:
            logger = logging

        cfg = getattr(self, "cfg", None)
        log_every = int(getattr(cfg, "log_every_steps", 20)) if cfg is not None else 20
        if log_every < 1:
            log_every = 1

        # Running accumulators for weighted averages (kept on device to avoid syncs).
        # ``_n`` tracks per-step sample count per batch sum; other keys are value * batch sum.
        run_sum: Dict[str, torch.Tensor] = {}
        run_n: float = 0.0

        epoch_sum: Dict[str, torch.Tensor] = {}
        epoch_n: float = 0.0

        last_logged_scalars: Dict[str, float] = {}
        last_logged_step = step

        with tqdm.tqdm(total=len(train_data), ascii=True) as pbar:
            pbar.update(0)
            for batch in train_data:
                step += 1
                train_log = self.train_step(batch)
                assert isinstance(train_log, dict), "train_step should return a dict."

                # Pull out sample count for this batch
                b_n_val = train_log.get("_n")
                if b_n_val is None:
                    b_n = 1.0
                else:
                    b_n = float(b_n_val.item()) if isinstance(b_n_val, torch.Tensor) else float(b_n_val)

                # Accumulate running (running sum tensors on device, weighted by _n
                for key, value in train_log.items():
                    if key == "_n":
                        continue
                    if not isinstance(value, torch.Tensor):
                        continue
                    if run_sum.get(key) is None:
                        run_sum[key] = value * b_n
                        epoch_sum[key] = value * b_n
                    else:
                        run_sum[key] = run_sum[key] + value * b_n
                        epoch_sum[key] = epoch_sum[key] + value * b_n
                run_n += b_n
                epoch_n += b_n

                # Periodically log: move accumulated averages to CPU once per log_every
                if step - last_logged_step >= log_every or step == log_every:
                    log_str = ""
                    denom = max(run_n, 1e-9)
                    for key, t in run_sum.items():
                        v = float((t / denom).detach().cpu().item())
                        last_logged_scalars[key] = v
                        log_str += f"{key}: {v:.4f} "
                        try:
                            mlflow.log_metric(f"train_{key}", v, step=step)
                        except Exception:
                            pass
                        if self.tb_writer is not None:
                            self.tb_writer.add_scalar(f"train/{key}", v, global_step=step)
                    pbar.set_description(log_str)
                    # Reset running accumulators for next window
                    for key in list(run_sum.keys()):
                        run_sum[key] = torch.zeros_like(run_sum[key])
                    run_n = 0.0
                    last_logged_step = step

                    # LR: once per window (it's a cheap host-side scalar)
                    try:
                        lr = self.optimizer.param_groups[0]["lr"]
                        mlflow.log_metric("learning_rate", lr, step=step)
                        if self.tb_writer is not None:
                            self.tb_writer.add_scalar(
                                "train/learning_rate", lr, global_step=step
                            )
                    except Exception:
                        pass

                # Callbacks: pass latest-logged scalars (cheap, on host) with a
                # "step-only" view so checkpoint / early-stop callbacks do not
                # force a per-step device sync.
                if callbacks is not None:
                    cb_log = dict(last_logged_scalars)
                    for callback in callbacks:
                        callback(
                            self,
                            step,
                            epoch,
                            cb_log,
                            isValPhase=False,
                            logger=logger,
                        )
                pbar.update(1)

        # Final tqdm refresh at epoch end: print epoch-level weighted averages (sync once).
        epoch_avg: Dict[str, float] = {}
        denom = max(epoch_n, 1e-9)
        for key, t in epoch_sum.items():
            if isinstance(t, torch.Tensor):
                v = float((t / denom).detach().cpu().item())
            else:
                v = float(t) / denom
            epoch_avg[key] = v
            logger.info(f"Epoch {epoch} - {key}: {v:.4f}")
            try:
                mlflow.log_metric(f"train_epoch_{key}", v, step=step)
            except Exception:
                pass
            if self.tb_writer is not None:
                self.tb_writer.add_scalar(f"train_epoch/{key}", v, global_step=epoch)

        if eval_data is not None:
            self.network.eval()
            logger.info("Performing validation...")

            eval_logs = self._run_eval_loop(eval_data, logger, step, split="val")

            # Callbacks
            if callbacks is not None:
                for callback in callbacks:
                    callback(
                        self, step, epoch, eval_logs, isValPhase=True, logger=logger
                    )
        return step

    def _reset_eval_accumulators(self):
        """Clear the per-sample predictions used for full-set metrics."""
        self._val_labels = []
        self._val_preds = []

    def _run_eval_loop(
        self,
        data: Iterable,
        logger: logging.Logger,
        step: int,
        split: str = "val",
    ) -> Dict:
        """Evaluate ``data`` once and return sample-weighted metrics.

        Batch metrics are aggregated with per-batch sample counts (so unequal
        last batches do not bias the result), and the dataset-level
        ``uw_acc`` (UAR), ``acc``, ``w_acc``, ``macro_f1`` and ``w_f1`` are
        computed from the accumulated per-sample predictions instead of being
        averaged over batches.
        """
        self._reset_eval_accumulators()
        eval_sum: Dict[str, torch.Tensor] = {}
        eval_n: float = 0.0
        for batch in tqdm.tqdm(data, ascii=True):
            val_log = self.test_step(batch)
            b_n_val = val_log.get("_n")
            b_n = 1.0 if b_n_val is None else float(b_n_val)
            for key, value in val_log.items():
                if key == "_n":
                    continue
                if not isinstance(value, torch.Tensor):
                    continue
                if eval_sum.get(key) is None:
                    eval_sum[key] = value * b_n
                else:
                    eval_sum[key] = eval_sum[key] + value * b_n
            eval_n += b_n

        out: Dict[str, float] = {}
        denom = max(eval_n, 1e-9)
        for key, t in eval_sum.items():
            if isinstance(t, torch.Tensor):
                out[key] = float((t / denom).detach().cpu().item())
            else:
                out[key] = float(t) / denom

        # Dataset-level metrics from the accumulated predictions.
        if self._val_labels:
            uw_acc, acc, w_acc = metric_utils.calculate_accuracy(
                self._val_labels, self._val_preds
            )
            macro_f1, weighted_f1, _ = metric_utils.calculate_f1_score(
                self._val_labels, self._val_preds
            )
            out.update(
                uw_acc=uw_acc,
                acc=acc,
                w_acc=w_acc,
                macro_f1=macro_f1,
                w_f1=weighted_f1,
            )
        self._reset_eval_accumulators()

        postfix = ""
        for key, v in out.items():
            postfix += f"{key}: {v:.4f} "
            try:
                mlflow.log_metric(f"{split}_{key}", v, step=step)
            except Exception:
                pass
            if self.tb_writer is not None:
                self.tb_writer.add_scalar(f"{split}/{key}", v, global_step=step)
        logger.info(f"{'Validation' if split == 'val' else 'Test'}: {postfix}")
        return out

    def evaluate(
        self,
        test_data: Iterable,
        logger: logging.Logger = None,
        split: str = "test",
    ) -> Dict:
        """Evaluate a held-out loader and return its metrics.

        Unlike training-time validation this is *not* used for model selection;
        call it once after ``fit`` on the held-out split of the chosen protocol.

        Args:
            test_data (Iterable): Held-out data loader.
            logger (logging.Logger, optional): Logger. Defaults to ``logging``.
            split (str): Log prefix (``"test"`` by default).

        Returns:
            Dict: ``loss``, ``acc``, ``uw_acc`` (UAR), ``w_acc``, ``macro_f1``,
            ``w_f1`` for the whole split.
        """
        self.network.eval()
        if logger is None:
            logger = logging
        return self._run_eval_loop(test_data, logger, self.global_step, split=split)

    def summary(self, input_shapes: Union[Tuple, List, Dict]):
        """Print a summary of the model.

        Args:
            input_shapes (Union[Tuple, List, Dict]): The input shapes.
        """
        summary(self, input_shapes)

    def save(self, path: str, step=None) -> str:
        """Save entire model to a checkpoint directory.

        Args:
            path (str): Path to the checkpoint directory.
            step (int, optional): Current step. Defaults to None.
        Returns:
            str: Path to the checkpoint file.
        """
        ckpt_path = os.path.join(path, "checkpoint_{}.pt".format(step))
        torch.save(self.network, ckpt_path)
        return ckpt_path

    @classmethod
    def load(self, path: str):
        """Load model from a checkpoint file.

        Args:
            path (str): Path to the checkpoint file.

        Returns:
            TorchTrainer: The loaded model.
        """
        return torch.load(path)

    def save_weights(self, path: str, step=None):
        """Save the model weights to a checkpoint directory.

        Args:
            path (str): Path to the checkpoint directory.
            step (int, optional): Current step. Defaults to None.
        """
        ckpt_path = os.path.join(path, "checkpoint_{}.pth".format(step))
        torch.save(self.network.state_dict(), ckpt_path)
        return ckpt_path

    def load_weights(self, path: str, device: str = "cpu"):
        """Load the model weights from a checkpoint file.

        Args:
            path (str): Path to the checkpoint file.
            device (str, optional): Device to load the weights on. Defaults to "cpu".
        """
        self.network.load_state_dict(torch.load(path), map_location=device)

    def save_all_states(self, path: str, global_epoch: int, global_step: int):
        checkpoint = {
            "epoch": global_epoch,
            "global_step": global_step,
            "state_dict_network": self.network.state_dict(),
            "state_optimizer": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            checkpoint["state_lr_scheduler"] = self.scheduler.state_dict()

        ckpt_path = os.path.join(
            path, "checkpoint_{}_{}.pt".format(global_epoch, global_step)
        )
        torch.save(checkpoint, ckpt_path)
        return ckpt_path

    def load_all_states(self, path: str, device: str = "cpu"):
        dict_checkpoint = torch.load(os.path.join(path), map_location=device)

        self.start_epoch = dict_checkpoint["epoch"]
        self.global_step = dict_checkpoint["global_step"]
        self.network.load_state_dict(dict_checkpoint["state_dict_network"])
        self.optimizer.load_state_dict(dict_checkpoint["state_optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(dict_checkpoint["state_lr_scheduler"])

        logging.info("Successfully loaded checkpoint from {}".format(path))
        logging.info("Resume training from epoch {}".format(self.start_epoch))

    def set_start_epoch(self, start_epoch: int):
        self.start_epoch = start_epoch

    def set_global_step(self, global_step: int):
        self.global_step = global_step

    def compile(
        self,
        optimizer: Union[str, torch.optim.Optimizer] = "sgd",
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
    ):
        """Compile the model with the given optimizer.

        Args:
            optimizer (Union[str, torch.optim.Optimizer], optional): The optimizer to use. Defaults to "sgd".
            scheduler (torch.optim.lr_scheduler._LRScheduler, optional): The scheduler to use. Defaults to None.

        Raises:
            AttributeError: This method must be called after the model is built.
            NotImplementedError: The given optimizer is not implemented.
        """
        assert isinstance(
            optimizer, (str, torch.optim.Optimizer)
        ), "Optimizer must be a string or a torch optimizer."
        try:
            self.network
        except AttributeError:
            raise AttributeError(
                "Please add your model to the self.network attribute in the constructor!"
            )

        if type(optimizer) == str:
            available_optimizers = {
                "sgd": optimizers.sgd(
                    self.network.parameters(), learning_rate=0.01, momentum=0.9
                ),
                "adam": optimizers.adam(self.network.parameters(), learning_rate=0.01),
                "rmsprop": optimizers.rmsprop(
                    self.network.parameters(), learning_rate=0.01
                ),
                "adagrad": optimizers.adagrad(
                    self.network.parameters(), learning_rate=0.01
                ),
                "adamw": optimizers.adamw(
                    self.network.parameters(), learning_rate=0.01, weight_decay=0.01
                ),
            }
            optimizer = available_optimizers.get(optimizer, None)
            if optimizer is None:
                raise NotImplementedError(
                    "{} is not found. List of available optimizers: {}".format(
                        optimizer, list(available_optimizers.keys())
                    )
                )
        self.optimizer = optimizer
        self.scheduler = scheduler

    def fit(
        self,
        train_data: Iterable,
        epochs: int,
        eval_data: Iterable = None,
        test_data: Iterable = None,
        callbacks: List[Callback] = None,
    ):
        """Hyper API for training the model.

        Args:
            train_data (Iterable): Training data.
            epochs (int): Number of epochs to train.
            eval_data (Iterable, optional): Validation data used for early
                stopping / best-checkpoint selection. Must be disjoint from the
                held-out evaluation split.
            test_data: **Not supported.** Evaluating a held-out test split every
                epoch would leak it into model selection (the reported test
                numbers would no longer be out-of-sample). Call
                :meth:`evaluate` once after training instead.
            callbacks (List[Callback], optional): List of callbacks which will be called during training. Defaults to None.
        Raises:
            AttributeError: This method must be called after the model is compiled.
            ValueError: If ``test_data`` is passed.
        """
        if test_data is not None:
            raise ValueError(
                "fit(test_data=...) is not supported: evaluating the held-out "
                "split during training leaks it into model selection. Pass the "
                "validation split as eval_data and call trainer.evaluate(test_loader) "
                "once after training."
            )
        try:
            self.optimizer
        except AttributeError:
            raise AttributeError("Please compile the model first!")

        assert (
            isinstance(callbacks, list) or callbacks is None
        ), "Callbacks must be a list of Callback objects"

        # Init mlflow
        self.log_dir = os.path.join(
            self.log_dir, "logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        os.makedirs(self.log_dir, exist_ok=True)
        # Disk-friendly switches: mlflow (file store) and TensorBoard write many
        # small files per step/epoch and can exhaust the quota on shared volumes.
        # Disable via cfg.use_mlflow=False / cfg.use_tensorboard=False.
        use_mlflow = getattr(getattr(self, "cfg", None), "use_mlflow", True)
        use_tb = getattr(getattr(self, "cfg", None), "use_tensorboard", True)
        # TensorBoard writer (writes events into this run's log dir)
        self.tb_writer = SummaryWriter(log_dir=self.log_dir) if use_tb else None
        # Logger
        logging.getLogger().setLevel(logging.INFO)
        file_handler = logging.FileHandler(os.path.join(self.log_dir, "train.log"))
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        logger = logging.getLogger("Training")
        logger.addHandler(file_handler)
        logger.addHandler(logging.StreamHandler())

        mlflow_ctx = nullcontext()
        if use_mlflow:
            mlflow.set_tracking_uri(
                uri=f'file://{os.path.abspath(os.path.join(self.log_dir, "mlruns"))}'
            )
            mlflow_ctx = mlflow.start_run()
        global_step = self.global_step
        # ``stop_training`` is flipped to True by an ``EarlyStoppingCallback``
        # (or any callback) to request early termination of the epoch loop.
        self.stop_training = False
        # Start training
        with mlflow_ctx:
            for epoch in range(self.start_epoch, epochs + 1):
                logger.info(f"Epoch {epoch}/{epochs}")
                global_step = self.train_epoch(
                    global_step,
                    epoch,
                    train_data,
                    eval_data,
                    logger,
                    callbacks=callbacks,
                )
                self.lr_scheduler(global_step, epoch)
                if self.stop_training:
                    logger.info(
                        f"Early stopping triggered; stopping training at epoch "
                        f"{epoch}/{epochs}."
                    )
                    break
            if self.tb_writer is not None:
                self.tb_writer.close()

    def lr_scheduler(self, step: int, epoch: int) -> None:
        """Learning rate scheduler.

        Args:
            step (int): Current step.
            epoch (int): Current epoch.
        """
        if self.scheduler is not None:
            self.scheduler.step()

    @abstractmethod
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Train step for the model.

        Args:
            batch (Dict[str, torch.Tensor]): Your inputs should be compressed into a dictionary or list.
            For example, {"inputs_1": inputs_1, "inputs_2": inputs_2} or [inputs_1, inputs_2]

        Returns:
            Dict[str, torch.Tensor]: The outputs must be a dictionary which contains the information that you want to log.
            For example, {"loss": loss, "metrics": metrics}, loss and metrics need to be a scalar.
        """
        pass

    @abstractmethod
    def test_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Test step for the model.

        Args:
            batch (Dict[str, torch.Tensor]): Your inputs should be compressed into a dictionary or list.
            For example, {"inputs_1": inputs_1, "inputs_2": inputs_2} or [inputs_1, inputs_2]

        Returns:
            Dict[str, torch.Tensor]: The outputs must be a dictionary which contains the information that you want to log.
            For example, {"loss": loss, "metrics": metrics}, loss and metrics need to be a scalar.
        """
        pass
