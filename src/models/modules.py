import os
import torch.nn as nn
import torchaudio
from transformers import (
    BertConfig,
    BertModel,
    RobertaConfig,
    RobertaModel,
    FocalNetConfig,
    FocalNetModel,
)

from configs.base import Config

# BERT is loaded from the Hugging Face hub (auto-downloaded on first use).
# To use a local copy instead, set the ``CF_GCA_BERT_PATH`` environment
# variable to the directory containing the ``bert-base-uncased`` weights.
_BERT_PATH = os.environ.get("CF_GCA_BERT_PATH", "bert-base-uncased")


def build_bert_encoder() -> nn.Module:
    """A function to build bert encoder"""
    config = BertConfig.from_pretrained(
        _BERT_PATH, output_hidden_states=True, output_attentions=True
    )
    bert = BertModel.from_pretrained(_BERT_PATH, config=config)
    return bert


class HuBertBase(nn.Module):
    def __init__(self, **kwargs):
        super(HuBertBase, self).__init__(**kwargs)
        bundle = torchaudio.pipelines.HUBERT_BASE
        self.model = bundle.get_model()

    def forward(self, x):
        features, _ = self.model(x)
        return features


def configure_audio_trainable(audio_encoder: nn.Module, cfg: Config) -> None:
    """Set trainability of the audio encoder parameters.

    - ``cfg.audio_unfreeze=True``: unfreeze everything.
    - ``cfg.audio_unfreeze_last_layers=N``: unfreeze only the last ``N``
      transformer layers of HuBERT plus the final layer norm (recommended for
      small GPUs); the CNN feature extractor stays frozen.
    - otherwise: fully frozen (default).

    Random layer dropout (a pretraining regularizer in torchaudio's HuBERT)
    is disabled whenever the encoder is used for training, so frozen-layer
    outputs stay deterministic during fine-tuning.
    """
    model = getattr(audio_encoder, "model", None)
    transformer = getattr(getattr(model, "encoder", None), "transformer", None)
    if transformer is not None and getattr(transformer, "layer_drop", 0.0) > 0:
        transformer.layer_drop = 0.0

    if getattr(cfg, "audio_unfreeze", False):
        for p in audio_encoder.parameters():
            p.requires_grad = True
        return

    for p in audio_encoder.parameters():
        p.requires_grad = False

    last_layers = int(getattr(cfg, "audio_unfreeze_last_layers", 0))
    if last_layers <= 0 or transformer is None:
        return

    layers = list(getattr(transformer, "layers", None) or [])
    for layer in layers[-last_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    if getattr(transformer, "layer_norm", None) is not None:
        for p in transformer.layer_norm.parameters():
            p.requires_grad = True


def build_hubert_base_encoder(cfg: Config) -> nn.Module:
    """A function to build hubert encoder"""
    return HuBertBase()


class IdentityAudioEncoder(nn.Module):
    """Passthrough encoder for pre-extracted audio features (emotion2vec).

    The dataloader already loads ``(T, 768)`` features; this just returns them
    unchanged so the rest of the network treats them exactly like HuBERT outputs.
    """

    def forward(self, x):
        return x


def build_identity_audio_encoder(cfg: Config) -> nn.Module:
    return IdentityAudioEncoder()


def build_audio_encoder(cfg: Config) -> nn.Module:
    """A function to build audio encoder

    Args:
        cfg (Config): Config object

    Returns:
        nn.Module: Audio encoder
    """
    type = cfg.audio_encoder_type

    encoders = {
        "hubert_base": build_hubert_base_encoder,
        "emotion2vec": build_identity_audio_encoder,
    }
    assert type in encoders.keys(), f"Invalid audio encoder type: {type}"
    return encoders[type](cfg)


def build_text_encoder(type: str = "bert") -> nn.Module:
    """A function to build text encoder

    Args:
        type (str, optional): Type of text encoder. Defaults to "bert".

    Returns:
        torch.nn.Module: Text encoder
    """
    encoders = {
        "bert": build_bert_encoder,
    }
    assert type in encoders.keys(), f"Invalid text encoder type: {type}"
    return encoders[type]()
