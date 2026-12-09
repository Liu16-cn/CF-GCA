import logging
from typing import Dict

import torch
from torch import Tensor
from configs.base import Config
from models.networks import CFGCA
from utils.torch.trainer import TorchTrainer


class Trainer(TorchTrainer):
    def __init__(
        self,
        cfg: Config,
        network: CFGCA,
        criterion: torch.nn.CrossEntropyLoss = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.network = network
        self.criterion = criterion
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network.to(self.device)
        self.contrastive_loss_weight = getattr(cfg, 'contrastive_loss_weight', 0.1)
        self.use_contrastive_loss = getattr(cfg, 'use_contrastive_loss', True)
        # Accumulators for full-set validation metrics (macro-F1 / balanced acc)
        self._val_labels = []
        self._val_preds = []
        # AMP GradScaler (no-op on CPU)
        use_amp = getattr(cfg, 'use_amp', True) and self.device.type == "cuda"
        self.use_amp = use_amp
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        # Gradient clipping (0 = disabled)
        self.grad_clip_norm = float(getattr(cfg, 'grad_clip_norm', 0.0))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _move_to_device(self, batch):
        input_text, input_audio, label = batch
        non_blocking = self.device.type == "cuda"
        input_audio = input_audio.to(self.device, non_blocking=non_blocking)
        label = label.to(self.device, non_blocking=non_blocking)
        input_text = input_text.to(self.device, non_blocking=non_blocking)
        return input_text, input_audio, label

    # ------------------------------------------------------------------
    # train_step
    # ------------------------------------------------------------------
    def train_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        self.network.train()
        self.optimizer.zero_grad(set_to_none=True)

        input_text, input_audio, label = self._move_to_device(batch)
        batch_size = label.numel()

        with torch.cuda.amp.autocast(enabled=self.use_amp):
            if self.use_contrastive_loss:
                fwd_kwargs = {}
                if getattr(self.cfg, "contrastive_loss_type", "instance") == "supcon":
                    fwd_kwargs["labels"] = label
                output, cls_token, text_norm, audio_norm, contrastive_loss = self.network(
                    input_text, input_audio, return_contrastive_loss=True, **fwd_kwargs
                )
                classification_loss = self.criterion(output, label)
                total_loss = classification_loss + self.contrastive_loss_weight * contrastive_loss
            else:
                output, cls_token, text_norm, audio_norm = self.network(
                    input_text, input_audio, return_contrastive_loss=False
                )
                classification_loss = self.criterion(output, label)
                total_loss = classification_loss
                # keep a zero tensor so downstream logging keys stay consistent
                contrastive_loss = total_loss.new_zeros(())

        if self.use_amp:
            self.scaler.scale(total_loss).backward()
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip_norm)
            self.optimizer.step()

        with torch.no_grad():
            _, preds = torch.max(output, 1)
            accuracy = (preds == label).float().mean()

        # Return CUDA tensors (no .item() / .cpu() yet) plus batch count;
        # train_epoch aggregates them and syncs to CPU only for logging.
        return {
            "loss": total_loss.detach(),
            "classification_loss": classification_loss.detach(),
            "contrastive_loss": contrastive_loss.detach(),
            "acc": accuracy.detach(),
            "_n": torch.tensor(batch_size, device=self.device),
        }

    # ------------------------------------------------------------------
    # test_step (eval phase: skip contrastive loss computation)
    # ------------------------------------------------------------------
    def test_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        self.network.eval()
        input_text, input_audio, label = self._move_to_device(batch)
        batch_size = label.numel()

        with torch.cuda.amp.autocast(enabled=self.use_amp):
            with torch.no_grad():
                # Eval phase: no contrastive loss needed; still call forward w/o
                # return_contrastive_loss to avoid the extra sim-mat / logits.
                output, cls_token, text_norm, audio_norm = self.network(
                    input_text, input_audio, return_contrastive_loss=False
                )
                classification_loss = self.criterion(output, label)
                _, preds = torch.max(output, 1)
                accuracy = (preds == label).float().mean()

                # Accumulate for full-set macro-F1 / balanced accuracy monitoring
                self._val_labels.extend(label.detach().cpu().tolist())
                self._val_preds.extend(preds.detach().cpu().tolist())

        return {
            "loss": classification_loss.detach(),
            "classification_loss": classification_loss.detach(),
            "contrastive_loss": classification_loss.new_zeros(()),
            "acc": accuracy.detach(),
            "_n": torch.tensor(batch_size, device=self.device),
        }
