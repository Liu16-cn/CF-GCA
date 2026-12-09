"""Compute parameter counts and inference latency for CF-GCA vs MemoCMT.

Builds both models from their actual training configs and reports:
  * total / trainable / frozen parameters (in millions),
  * the parameter overhead added by CF-GCA over MemoCMT,
  * optional per-sample inference latency averaged over N forward passes with
    dummy inputs of IEMOCAP dimensions (text 297 tokens, audio 8 s @ 16 kHz),
    matching the protocol used for the paper's efficiency table.

Usage (from scripts/):
    python calc_params_latency.py
    python calc_params_latency.py --no_latency
    python calc_params_latency.py --audio_len 80000 --num_runs 50 --batch_size 1
"""

import argparse
import logging
import os
import sys
import time

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import torch

from utils.configs import get_options
from models import networks


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def build_model(cfg_path, model_type):
    cfg = get_options(cfg_path)
    logging.info(
        f"Config: {os.path.basename(cfg_path)} (name={cfg.name}, "
        f"model={cfg.model_type}, num_classes={cfg.num_classes}, "
        f"heads={cfg.num_attention_head}, dropout={cfg.dropout})"
    )
    return getattr(networks, model_type)(cfg), cfg


def measure_latency(model, device, text_len, audio_len,
                    batch_size, num_runs, warmup):
    """Average forward time in ms per sample (eval mode, no grad)."""
    model.to(device)
    model.eval()
    input_ids = torch.randint(1, 30000, (batch_size, text_len), device=device)
    audio = torch.randn(batch_size, audio_len, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids, audio, return_contrastive_loss=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(num_runs):
            model(input_ids, audio, return_contrastive_loss=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / (num_runs * batch_size)


def main(args):
    logging.info(f"Building CF-GCA from {args.cfg_cfgca} ...")
    cfgca, _ = build_model(args.cfg_cfgca, "CFGCA")
    logging.info(f"Building MemoCMT from {args.cfg_memocmt} ...")
    memocmt, _ = build_model(args.cfg_memocmt, "MemoCMT")

    c_total, c_train, c_frozen = count_params(cfgca)
    m_total, m_train, m_frozen = count_params(memocmt)

    print("=" * 78)
    print("Parameter counts (million)")
    print("=" * 78)
    print(f"{'Model':<12}{'Total (M)':>12}{'Trainable (M)':>16}{'Frozen (M)':>14}")
    print(f"{'MemoCMT':<12}{m_total / 1e6:>12.2f}{m_train / 1e6:>16.2f}{m_frozen / 1e6:>14.2f}")
    print(f"{'CF-GCA':<12}{c_total / 1e6:>12.2f}{c_train / 1e6:>16.2f}{c_frozen / 1e6:>14.2f}")
    print("-" * 78)
    print(f"Overhead (CF-GCA - MemoCMT): {(c_total - m_total) / 1e6:.2f} M")
    print(f"Trainable ratio: CF-GCA {c_train / c_total * 100:.2f}%, "
          f"MemoCMT {m_train / m_total * 100:.2f}%")

    if args.no_latency:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Measuring latency on {device} "
                 f"(text_len={args.text_len}, audio_len={args.audio_len}, "
                 f"batch={args.batch_size}, runs={args.num_runs})")
    m_ms = measure_latency(
        memocmt, device, args.text_len, args.audio_len,
        args.batch_size, args.num_runs, args.warmup,
    )
    c_ms = measure_latency(
        cfgca, device, args.text_len, args.audio_len,
        args.batch_size, args.num_runs, args.warmup,
    )
    print("=" * 78)
    print("Inference latency (ms / sample)")
    print("=" * 78)
    print(f"MemoCMT : {m_ms:8.2f}")
    print(f"CF-GCA  : {c_ms:8.2f}")
    print(f"Relative: CF-GCA is {c_ms / m_ms * 100 - 100:+.1f}% slower")


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg_cfgca",
        default="../src/configs/iemocap_cv.py",
        help="Final CF-GCA config (IEMOCAP by default; e.g. esd_cfgca_abl_a_cl.py).",
    )
    parser.add_argument(
        "--cfg_memocmt",
        default="../src/configs/iemocap_memocmt.py",
        help="MemoCMT baseline config for the same dataset.",
    )
    parser.add_argument("--text_len", type=int, default=297)
    parser.add_argument("--audio_len", type=int, default=128000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--no_latency", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    main(args)
