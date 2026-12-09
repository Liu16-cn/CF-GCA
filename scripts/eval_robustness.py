"""Evaluate a trained CF-GCA checkpoint under controlled modality perturbations.

The reviewers asked for evidence that the gate actually suppresses unreliable
cross-modal information. This script produces that evidence in two layers:

1. **task metrics** under corruption / incompleteness / conflict, and
2. **per-sample gate statistics** for every condition, dumped to ``gates_*.npz``
   so ``analyze_gates.py`` can test whether the gate moves in the expected
   direction (e.g. less audio evidence admitted when the audio is corrupted).

Conditions (all seeded, all reproducible):

===============  ===========================================================
clean            original test split
audio_snrXX      additive white noise at XX dB SNR (voice-active region only)
text_dropNN      NN % of the transcript words deleted
text_missing     transcript removed entirely (becomes the ``NULL`` token)
conflict_aNN     NN % of samples get the **audio of a different-emotion**
                 utterance (same speaker when possible); transcript kept
conflict_tNN     NN % of samples get the **transcript of a different-emotion**
                 utterance; audio kept
===============  ===========================================================

The confusion between "gate of the text-guided stream" and "gate of the
audio-guided stream" matters: in the text-guided stream the gate controls how
much *audio* evidence enters the text representation, in the audio-guided
stream it controls how much *text* evidence enters the audio representation.
Both are recorded.

Usage (from ``scripts/``)::

    python eval_robustness.py --run_dir working/checkpoints/IEMOCAP/CF-GCA_IEMOCAP/<run> \
        --seeds 0,1,2,3,4 --out working/robustness/iemocap_main

    python eval_robustness.py --random_init --limit 32 --out working/robustness/smoke
"""

import argparse
import csv
import json
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.base import Config
from data.dataloader import BaseDataset
from models import networks
from utils import metrics as metric_utils
from utils import perturbations as perturb

CONDITION_HEADER = [
    "condition",
    "fold",
    "n",
    "prevalence",
    "uw_acc",
    "acc",
    "macro_f1",
    "gate_text_mean",
    "gate_audio_mean",
    "gate_text_low",
    "gate_audio_low",
    "uw_acc_conflicted",
    "uw_acc_consistent",
    "checkpoint",
]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _candidate_run_dirs(run_dir, seed=0, fold=None):
    """Directories that may hold the trained model of ``(fold, seed)``.

    Multi-seed runs use ``seed<i>``; cross-validation runs use ``fold<i>`` or
    ``fold<i>_seed<s>``. Supporting both means the same harness can analyse
    session-disjoint checkpoints.
    """
    names = []
    if fold is not None:
        names += ["fold{}_seed{}".format(fold, seed), "fold{}".format(fold)]
    names.append("seed{}".format(seed))
    return [os.path.join(run_dir, n) for n in names]


def resolve_cfg(run_dir: str, cfg_log: str = None, seed: int = 0,
                fold: int = None) -> Config:
    """Load the training config from a run directory (or an explicit cfg.log)."""
    candidates = []
    if cfg_log:
        candidates.append(cfg_log)
    if run_dir:
        candidates.append(os.path.join(run_dir, "cfg.log"))
        for d in _candidate_run_dirs(run_dir, seed, fold):
            candidates.append(os.path.join(d, "cfg.log"))
    for path in candidates:
        if path and os.path.exists(path):
            cfg = Config()
            cfg.load(path)
            return cfg
    raise FileNotFoundError(
        "No cfg.log found (looked at: {})".format(", ".join(str(c) for c in candidates))
    )


def resolve_checkpoint(run_dir: str, seed: int, fold: int = None) -> str:
    """Return the best checkpoint path of ``(fold, seed)``."""
    for run_subdir in _candidate_run_dirs(run_dir, seed, fold):
        base = os.path.join(run_subdir, "weights")
        for name in ("best_macro_f1", "best_uw_acc", "best_acc"):
            for fname in ("checkpoint_0_0.pt", "checkpoint_0.pth"):
                path = os.path.join(base, name, fname)
                if os.path.exists(path):
                    return path
    raise FileNotFoundError(
        "No checkpoint under {} (tried fold{f}_seed{s}, fold{f}, seed{s})".format(
            run_dir, f=fold, s=seed
        )
    )


def load_network(cfg: Config, ckpt_path: str = None, device: str = "cpu",
                 sim_scale: float = None):
    """Instantiate the model of ``cfg.model_type`` and load ``ckpt_path``.

    ``sim_scale`` optionally overwrites the learned feedback strength ``beta``
    after loading, which is a cheap way to probe how strong the feedback would
    have to be before the gate reacts at all.
    """
    network = getattr(networks, cfg.model_type)(cfg)
    if ckpt_path is not None:
        weight = torch.load(ckpt_path, map_location="cpu")
        if isinstance(weight, dict) and "state_dict_network" in weight:
            weight = weight["state_dict_network"]
        network.load_state_dict(weight)
    if sim_scale is not None and hasattr(network, "get_sim_scales"):
        for layer in (getattr(network, "text_fusion_layers", None),
                      getattr(network, "audio_fusion_layers", None)):
            if layer is not None and getattr(layer, "sim_scale", None) is not None:
                with torch.no_grad():
                    layer.sim_scale.fill_(float(sim_scale))
        logging.info("Overrode beta (sim_scale) to %.3f", sim_scale)
    network.to(device)
    network.eval()
    return network


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def build_conditions(args):
    """Return the list of conditions to run (each a small dict)."""
    conds = [{"name": "clean"}]
    for snr in args.snrs:
        conds.append({"name": "audio_snr{:g}".format(snr), "audio": ("snr", float(snr))})
    for p in args.drop_probs:
        conds.append(
            {"name": "text_drop{:02d}".format(int(round(p * 100))), "text": ("drop", float(p))}
        )
    if args.text_missing:
        conds.append({"name": "text_missing", "text": ("missing",)})
    for rate in args.conflict_rates:
        tag = int(round(rate * 100))
        conds.append({"name": "conflict_a{:03d}".format(tag), "conflict": ("audio", float(rate))})
        conds.append({"name": "conflict_t{:03d}".format(tag), "conflict": ("text", float(rate))})
    if args.conditions:
        wanted = {c.strip() for c in args.conditions.split(",") if c.strip()}
        conds = [c for c in conds if c["name"] in wanted]
    return conds


def _audio_transform(spec, seed):
    """Build the waveform transform for a condition (``None`` if unperturbed)."""
    if spec is None:
        return None
    kind, value = spec[0], spec[1]
    rng = np.random.default_rng(seed)
    if kind != "snr":
        raise ValueError("unknown audio perturbation: {}".format(spec))

    def _apply(wave):
        arr = wave.numpy() if isinstance(wave, torch.Tensor) else np.asarray(wave)
        out = perturb.add_white_noise(arr, value, rng)
        return torch.from_numpy(out) if isinstance(wave, torch.Tensor) else out

    return _apply


def _text_transform(spec, seed):
    """Build the transcript transform for a condition (``None`` if unperturbed)."""
    if spec is None:
        return None
    rng = np.random.default_rng(seed)
    kind = spec[0]
    if kind == "drop":
        return lambda text: perturb.drop_words(text, spec[1], rng)
    if kind == "missing":
        return perturb.remove_text
    raise ValueError("unknown text perturbation: {}".format(spec))


# ---------------------------------------------------------------------------
# Gate statistics
# ---------------------------------------------------------------------------
def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Per-sample mean of ``values`` (B, L[, D]) over valid positions in ``mask``."""
    if values is None:
        return np.full(mask.size(0), np.nan, dtype=np.float32)
    if values.dim() == 2:
        values = values.unsqueeze(-1)
    m = mask.unsqueeze(-1).to(values.dtype)
    denom = (m.sum(dim=(1, 2)) * values.size(-1)).clamp(min=1.0)
    return ((values * m).sum(dim=(1, 2)) / denom).cpu().numpy()


def _masked_low_fraction(values: torch.Tensor, mask: torch.Tensor, thr=0.5) -> np.ndarray:
    """Per-sample fraction of gate entries below ``thr`` (suppression proxy)."""
    if values is None:
        return np.full(mask.size(0), np.nan, dtype=np.float32)
    if values.dim() == 2:
        values = values.unsqueeze(-1)
    m = mask.unsqueeze(-1).to(values.dtype)
    denom = (m.sum(dim=(1, 2)) * values.size(-1)).clamp(min=1.0)
    low = ((values < thr).to(values.dtype) * m).sum(dim=(1, 2)) / denom
    return low.cpu().numpy()


# ---------------------------------------------------------------------------
# One condition
# ---------------------------------------------------------------------------
def _supports_gates(network):
    """Whether ``network.forward`` accepts ``return_gates`` (only CF-GCA does)."""
    cached = getattr(network, "_eval_supports_gates", None)
    if cached is None:
        import inspect

        cached = "return_gates" in inspect.signature(type(network).forward).parameters
        network._eval_supports_gates = cached
    return cached


def run_condition(cfg, network, samples, cond, seed, device, batch_size, groups=None):
    """Evaluate ``network`` on ``samples`` under the perturbation ``cond``."""
    rng = np.random.default_rng(seed)
    labels = np.asarray([s[2] for s in samples])

    data_list = samples
    donors = None
    if cond.get("conflict"):
        modality, rate = cond["conflict"]
        donors = perturb.build_conflict_pairs(labels, rate=rate, rng=rng, groups=groups)
        data_list = perturb.apply_conflict(samples, donors, modality=modality)

    ds = BaseDataset(
        cfg,
        data_list=data_list,
        audio_transform=_audio_transform(cond.get("audio"), seed),
        text_transform=_text_transform(cond.get("text"), seed),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    supports_gates = _supports_gates(network)

    rec = {
        "label": [],
        "pred": [],
        "prob": [],
        "gate_text": [],
        "gate_audio": [],
        "gate_text_low": [],
        "gate_audio_low": [],
        "sim_ta": [],
        "sim_at": [],
    }
    with torch.no_grad():
        for input_text, input_audio, label in loader:
            input_text = input_text.to(device)
            input_audio = input_audio.to(device)
            if supports_gates:
                out, _cls, extras = network(
                    input_text,
                    input_audio,
                    return_contrastive_loss=False,
                    return_gates=True,
                )
            else:
                # Baselines without the gating unit: metrics only, gates = NaN.
                out = network(input_text, input_audio, return_contrastive_loss=False)[0]
            prob = torch.softmax(out.float(), dim=-1)
            rec["label"].append(label.cpu().numpy())
            rec["pred"].append(prob.argmax(-1).cpu().numpy())
            rec["prob"].append(prob.max(-1).values.cpu().numpy())
            if supports_gates:
                rec["gate_text"].append(_masked_mean(extras["gate_text"], extras["text_mask"]))
                rec["gate_audio"].append(_masked_mean(extras["gate_audio"], extras["audio_mask"]))
                rec["gate_text_low"].append(
                    _masked_low_fraction(extras["gate_text"], extras["text_mask"])
                )
                rec["gate_audio_low"].append(
                    _masked_low_fraction(extras["gate_audio"], extras["audio_mask"])
                )
                rec["sim_ta"].append(_masked_mean(extras["sim_ta"], extras["text_mask"]))
                rec["sim_at"].append(_masked_mean(extras["sim_at"], extras["audio_mask"]))
            else:
                n = int(out.shape[0])
                nan = np.full(n, np.nan, dtype=np.float32)
                for key in ("gate_text", "gate_audio", "gate_text_low", "gate_audio_low",
                            "sim_ta", "sim_at"):
                    rec[key].append(nan)

    data = {k: np.concatenate(v) for k, v in rec.items()}
    data["label"] = data["label"].astype(np.int64)
    data["pred"] = data["pred"].astype(np.int64)
    data["conflict"] = (
        (donors >= 0) if donors is not None else np.zeros(len(samples), dtype=bool)
    )
    if donors is not None:
        data["donor"] = donors

    uw, acc, _ = metric_utils.calculate_accuracy(data["label"], data["pred"])
    macro_f1, _, _ = metric_utils.calculate_f1_score(
        data["label"], data["pred"], labels=list(range(cfg.num_classes))
    )
    row = {
        "condition": cond["name"],
        "n": int(len(data["label"])),
        "prevalence": float(perturb.conflict_prevalence(donors)) if donors is not None else 0.0,
        "uw_acc": round(uw * 100, 2),
        "acc": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "gate_text_mean": round(float(np.nanmean(data["gate_text"])), 4),
        "gate_audio_mean": round(float(np.nanmean(data["gate_audio"])), 4),
        "gate_text_low": round(float(np.nanmean(data["gate_text_low"])), 4),
        "gate_audio_low": round(float(np.nanmean(data["gate_audio_low"])), 4),
    }
    if donors is not None and row["prevalence"] > 0:
        mask = data["conflict"]
        for key in ("uw_acc_conflicted", "uw_acc_consistent"):
            sub = mask if key.endswith("conflicted") else ~mask
            row[key] = (
                round(metric_utils.unweighted_accuracy(data["label"][sub], data["pred"][sub]) * 100, 2)
                if sub.sum() > 0
                else ""
            )
    return row, data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = resolve_cfg(args.run_dir, args.cfg_log, seed=args.seeds[0],
                      fold=0 if args.cv_folds >= 2 else None)
    if args.split:
        cfg.data_valid = args.split
    if args.data_root:
        cfg.data_root = args.data_root

    from utils.grouping import resolve_group_extractor

    _group_name, group_extractor = resolve_group_extractor(cfg.data_name, args.group_by)

    os.makedirs(args.out, exist_ok=True)
    conditions = build_conditions(args)
    logging.info("Conditions: %s", [c["name"] for c in conditions])

    if args.cv_folds >= 2:
        from data.dataloader import build_cv_fold_datasets

        units = [(f, s) for f in range(args.cv_folds) for s in args.seeds]
        logging.info(
            "Cross-validation mode: %d folds x %d seed(s); each fold is evaluated on its "
            "own held-out sessions", args.cv_folds, len(args.seeds),
        )
    else:
        units = [(None, s) for s in args.seeds]
        base_samples = BaseDataset(cfg, data_mode=cfg.data_valid).data_list
        logging.info(
            "Evaluating %d samples of %s (data_name=%s, model=%s)",
            len(base_samples), cfg.data_valid, cfg.data_name, cfg.model_type,
        )

    rows = []
    for fold, seed in units:
        if fold is None:
            samples = base_samples[: args.limit] if args.limit else base_samples
        else:
            _tr, _va, test_loader = build_cv_fold_datasets(
                cfg, fold, args.cv_folds, fold_seed=args.fold_seed,
                val_ratio=args.cv_val_ratio,
            )
            samples = test_loader.dataset.data_list
            if args.limit:
                samples = samples[: args.limit]
            logging.info(
                "fold %d: %d held-out samples", fold, len(samples),
            )

        groups = [group_extractor(s[0]) for s in samples] if group_extractor else None
        ckpt = None if args.random_init else resolve_checkpoint(
            args.run_dir, seed, fold=fold
        )
        network = load_network(cfg, ckpt, device=device, sim_scale=args.sim_scale)
        logging.info(
            "fold=%s seed=%s: checkpoint=%s", fold, seed, ckpt or "<random init>"
        )

        for cond in conditions:
            row, data = run_condition(
                cfg, network, samples, cond, seed + args.perturb_seed,
                device, args.batch_size, groups=groups,
            )
            row["checkpoint"] = ckpt or "<random init>"
            row["fold"] = "" if fold is None else fold
            rows.append(row)
            tag = "fold{}_{}".format(fold, seed) if fold is not None else "seed{}".format(seed)
            payload = dict(data, condition=cond["name"], seed=seed)
            if fold is not None:
                payload["fold"] = fold
            np.savez_compressed(
                os.path.join(args.out, "gates_{}_{}.npz".format(tag, cond["name"])),
                **payload,
            )
            logging.info(
                "  %-16s UW-ACC %5.2f  ACC %5.2f  gate_text %.3f (%s low %.2f)  "
                "gate_audio %.3f (%s low %.2f)",
                row["condition"], row["uw_acc"], row["acc"],
                row["gate_text_mean"], "audio", row["gate_text_low"],
                row["gate_audio_mean"], "text", row["gate_audio_low"],
            )

    csv_path = os.path.join(args.out, "robustness.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CONDITION_HEADER)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CONDITION_HEADER})
    with open(os.path.join(args.out, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)

    logging.info("Saved %d rows to %s", len(rows), csv_path)


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default=None,
                        help="Multi-seed run directory containing seed<i>/weights/.")
    parser.add_argument("--cfg_log", default=None, help="Explicit cfg.log path.")
    parser.add_argument("--seeds", default="0", help="Comma-separated training seeds.")
    parser.add_argument("--split", default=None, help="pkl to evaluate (default: cfg.data_valid).")
    parser.add_argument("--data_root", default=None, help="Override cfg.data_root.")
    parser.add_argument("--group_by", default="speaker",
                        help="Grouping used to keep conflict donors in the same speaker/session.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N samples.")
    parser.add_argument("--random_init", action="store_true",
                        help="Skip checkpoint loading (code smoke test only).")
    parser.add_argument("--perturb_seed", type=int, default=0)
    parser.add_argument("--sim_scale", type=float, default=None,
                        help="Override beta at inference time (diagnostic only; the "
                             "checkpoint was trained with its own learned beta).")
    parser.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5, 0])
    parser.add_argument("--drop_probs", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    parser.add_argument("--no_text_missing", dest="text_missing", action="store_false")
    parser.add_argument("--conflict_rates", type=float, nargs="+", default=[0.3, 1.0])
    parser.add_argument("--conditions", default=None,
                        help="Restrict to these condition names (comma separated).")
    parser.add_argument("--cv_folds", type=int, default=1,
                        help="If >= 2, evaluate each cross-validation fold on its own "
                             "held-out sessions (required for session-disjoint runs; "
                             "the global val/test pkls are seen during training there).")
    parser.add_argument("--fold_seed", type=int, default=0,
                        help="Fold assignment seed (must match the training run).")
    parser.add_argument("--cv_val_ratio", type=float, default=0.1,
                        help="Validation ratio used when rebuilding the fold loaders.")
    parser.add_argument("--out", default="working/robustness/run")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = arg_parser()
    args.seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    main(args)
