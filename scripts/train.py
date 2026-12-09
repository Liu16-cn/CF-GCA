import csv
import glob
import logging
import os
import sys

lib_path = os.path.abspath("").replace("scripts", "src")
sys.path.append(lib_path)

import argparse
import datetime
import random

import numpy as np
import torch
from torch import optim

import trainer as Trainer
from configs.base import Config
from data.dataloader import build_cv_fold_datasets, build_train_test_dataset
from models import losses, networks, optims
from models.optims import WarmupCosineScheduler
from utils.configs import get_options
from utils.torch.callbacks import CheckpointsCallback, EarlyStoppingCallback

# NOTE: ``eval`` is imported lazily inside ``evaluate_best`` to avoid the heavy
# matplotlib / seaborn import cost when only a single training run is needed and
# to keep the module-level import surface minimal.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    """Set random seeds across python/numpy/torch and enable cuDNN benchmark.

    ``cudnn.benchmark=True`` selects tuned kernels for the (largely fixed)
    input shapes used during training (fixed text_max_length / audio_max_length
    + padded batches). ``deterministic=False`` trades exact numerical
    reproducibility across runs for measurably faster conv / matmul kernels;
    set ``deterministic=True`` if you need byte-exact checksums across restarts.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    logging.info(f"Random seed set to {seed} (cudnn.benchmark=True)")


def reset_training_logger():
    """Clear handlers on the "Training" logger before a new run.

    ``TorchTrainer.fit()`` keeps appending FileHandler / StreamHandler to the
    "Training" logger without cleaning up. Over multiple seeds this would
    accumulate handlers and cross-write into previous runs' ``train.log`` files
    (and echo each line N times on the console). We reset it here so each run
    only owns its own handlers (added back by ``fit()``).
    """
    logger = logging.getLogger("Training")
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)


def _find_best_checkpoint(run_dir: str):
    """Locate the best checkpoint saved by ``CheckpointsCallback``.

    Prefers checkpoints selected by the metrics we actually report (validation
    macro-F1 / balanced accuracy), falling back to plain accuracy and finally
    any checkpoint under ``weights/``. Mirrors the lookup order used in
    ``scripts/eval.py`` for the ``.pt`` (``save_all_states=True``) vs ``.pth``
    (weights-only) variants.
    """
    for best_name in ("best_macro_f1", "best_uw_acc", "best_acc"):
        pt_path = os.path.join(run_dir, "weights", best_name, "checkpoint_0_0.pt")
        if os.path.exists(pt_path):
            return pt_path, True
        pth_path = os.path.join(run_dir, "weights", best_name, "checkpoint_0.pth")
        if os.path.exists(pth_path):
            return pth_path, False
    # Fallback: any checkpoint under weights/
    candidates = glob.glob(os.path.join(run_dir, "weights", "**", "*.pt"), recursive=True)
    if candidates:
        return candidates[0], True
    candidates = glob.glob(os.path.join(run_dir, "weights", "**", "*.pth"), recursive=True)
    if candidates:
        return candidates[0], False
    return None, False


def evaluate_best(cfg: Config, run_dir: str, eval_sets):
    """Evaluate the best checkpoint of one run on each dataset in ``eval_sets``.

    Reuses ``scripts.eval.eval`` so metric definitions stay in one place.

    Args:
        cfg: Config object (its ``data_valid`` is temporarily overridden per set).
        run_dir: Per-seed run directory containing ``weights/best_acc/``.
        eval_sets: List of pkl filenames, e.g. ``["val.pkl", "test.pkl"]``.

    Returns:
        Dict: ``{set_name: {metric_name: value_in_percent, ...}}``.
    """
    # Imported here to avoid a circular import at module load (eval.py also
    # manipulates sys.path for the src package).
    import eval as eval_module

    ckpt_path, all_state_dict = _find_best_checkpoint(run_dir)
    if ckpt_path is None:
        logging.error(f"No checkpoint found under {run_dir}/weights, skipping evaluation.")
        return {set_name: {} for set_name in eval_sets}

    original_data_valid = cfg.data_valid
    results = {}
    for set_name in eval_sets:
        logging.info(f"Evaluating best checkpoint on {set_name} ...")
        cfg.data_valid = set_name
        uw_acc, acc, w_acc, macro_f1, weighted_f1, per_class_f1, _, _ = eval_module.eval(
            cfg, ckpt_path, all_state_dict=all_state_dict, cm=False, save_plot=False
        )
        metrics = {
            "UW_ACC": round(uw_acc * 100, 2),
            "ACC": round(acc * 100, 2),
            "W_ACC": round(w_acc * 100, 2),
            "MACRO_F1": round(macro_f1 * 100, 2),
            "W_F1": round(weighted_f1 * 100, 2),
        }
        metrics.update(per_class_f1)
        results[set_name] = metrics
        logging.info(
            f"[{set_name}] UW_ACC={metrics['UW_ACC']} ACC={metrics['ACC']} "
            f"W_ACC={metrics['W_ACC']} MACRO_F1={metrics['MACRO_F1']} W_F1={metrics['W_F1']}"
        )
    cfg.data_valid = original_data_valid
    return results


def evaluate_loader(cfg: Config, ckpt_path: str, test_loader, all_state_dict: bool):
    """Evaluate a checkpoint on an in-memory (fold) test DataLoader.

    Mirrors ``eval_module.eval`` but accepts a DataLoader instead of reading a
    pkl file, so fold test sets can be evaluated without writing temp files.
    """
    import eval as eval_module

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = getattr(networks, cfg.model_type)(cfg)
    network.to(device)
    weight = torch.load(ckpt_path, map_location=torch.device(device))
    if all_state_dict:
        weight = weight["state_dict_network"]
    network.load_state_dict(weight)
    network.eval()

    y_actu, y_pred = [], []
    with torch.no_grad():
        for input_ids, audio, label in test_loader:
            input_ids = input_ids.to(device)
            audio = audio.to(device)
            label = label.to(device)
            output = network(input_ids, audio)[0]
            _, preds = torch.max(output, 1)
            y_actu.extend(label.detach().cpu().numpy().tolist())
            y_pred.extend(preds.detach().cpu().numpy().tolist())

    uw_acc, acc, w_acc = eval_module.calculate_accuracy(y_actu, y_pred)
    macro_f1, weighted_f1, per_class_f1 = eval_module.calculate_f1_score(
        y_actu, y_pred, labels=list(range(cfg.num_classes))
    )
    label_names = eval_module.get_label_names(cfg)
    if len(label_names) != len(per_class_f1):
        raise ValueError(
            "label_names length ({}) != num_classes ({}) for data_name={}".format(
                len(label_names), len(per_class_f1), cfg.data_name
            )
        )
    per_class_f1_dict = {
        f"F1_{name}": round(float(v) * 100, 2)
        for name, v in zip(label_names, per_class_f1)
    }
    metrics = {
        "UW_ACC": round(uw_acc * 100, 2),
        "ACC": round(acc * 100, 2),
        "W_ACC": round(w_acc * 100, 2),
        "MACRO_F1": round(macro_f1 * 100, 2),
        "W_F1": round(weighted_f1 * 100, 2),
    }
    metrics.update(per_class_f1_dict)
    return metrics


def _log_learned_beta(network):
    """Log the learned similarity-feedback strength(s) ``beta`` after training.

    With ``trainable_sim_scale=True`` the value drifts during training; the
    response letter should report the converged values next to the frozen-beta
    sweep produced by ``run_beta_sweep.py``.
    """
    getter = getattr(network, "get_sim_scales", None)
    if getter is None:
        return
    try:
        scales = getter()
    except Exception:  # pragma: no cover - logging must never break a run
        return
    if scales:
        logging.info(
            "Learned beta (sim_scale): %s",
            ", ".join(f"{k}={v:.4f}" for k, v in scales.items()),
        )


def _build_callbacks(cfg: Config, weight_dir: str):
    """Build the callback list for a single training run/fold.

    Always includes ``CheckpointsCallback``; appends ``EarlyStoppingCallback``
    when ``cfg.early_stopping`` is enabled. Validation data must be supplied to
    ``trainer.fit()`` (``eval_data=...``) for early stopping to fire.
    """
    ckpt_callback = CheckpointsCallback(
        checkpoint_dir=weight_dir,
        save_freq=cfg.save_freq,
        max_to_keep=cfg.max_to_keep,
        save_best_val=cfg.save_best_val,
        save_all_states=cfg.save_all_states,
        save_best_keys=getattr(cfg, "save_best_keys", None),
    )
    callbacks = [ckpt_callback]
    if cfg.early_stopping:
        early_stop_callback = EarlyStoppingCallback(
            monitor=cfg.early_stopping_monitor,
            patience=cfg.early_stopping_patience,
            min_delta=cfg.early_stopping_min_delta,
            mode=cfg.early_stopping_mode,
        )
        callbacks.append(early_stop_callback)
        logging.info(
            f"Early stopping enabled: monitor={cfg.early_stopping_monitor}, "
            f"patience={cfg.early_stopping_patience}, mode={cfg.early_stopping_mode}."
        )
    return callbacks


def _compute_class_weights(labels, num_classes):
    """Inverse-frequency class weights (normalized to sum to 1 over classes)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    return weights.tolist()


def _build_lr_scheduler(cfg: Config, optimizer):
    """Build the LR scheduler: warmup+cosine (``warmup_cosine``) or StepLR."""
    sched_type = getattr(cfg, "lr_scheduler_type", "step")
    if sched_type == "warmup_cosine":
        scheduler = WarmupCosineScheduler(
            optimizer,
            total_epochs=cfg.num_epochs,
            warmup_epochs=getattr(cfg, "warmup_epochs", 2),
            min_lr_ratio=getattr(cfg, "lr_min_ratio", 0.01),
        )
        logging.info(
            f"Using warmup+cosine LR scheduler "
            f"(epochs={cfg.num_epochs}, warmup={getattr(cfg, 'warmup_epochs', 2)})."
        )
        return scheduler
    if cfg.learning_rate_step_size is not None:
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.learning_rate_step_size,
            gamma=cfg.learning_rate_gamma,
        )
    return None


def train_one_run(cfg: Config, seed: int, base_dir: str, eval_sets):
    """Run a single training pass with the given seed, then evaluate.

    The loader returned by ``build_train_test_dataset`` is the *validation*
    loader (it reads ``cfg.data_valid``, ``val.pkl`` by default). Model
    selection therefore never touches the held-out split that ``eval_sets``
    refers to.

    Args:
        cfg: Config object.
        seed: Random seed for this run.
        base_dir: Parent directory; per-run artifacts go to ``{base_dir}/seed{seed}``.
        eval_sets: Datasets to evaluate after training.

    Returns:
        Dict: nested metrics ``{set_name: {metric: value}}``.
    """
    eval_split = cfg.data_valid if cfg.data_valid is not None else "val.pkl"
    if eval_split == "test.pkl":
        raise ValueError(
            "cfg.data_valid points at test.pkl: the held-out split would then be "
            "used for early stopping and best-checkpoint selection. Set "
            "cfg.data_valid to a real validation split (e.g. 'val.pkl') or use the "
            "K-fold path (cv_folds >= 2), which carves a validation subset out of "
            "the training folds."
        )

    set_seed(seed)
    # Augmentation stream seed (recorded in cfg.log): distinct per training seed.
    cfg.train_aug_seed = seed

    logging.info("Initializing model...")
    try:
        network = getattr(networks, cfg.model_type)(cfg)
        network.to(device)
    except AttributeError:
        raise NotImplementedError("Model {} is not implemented".format(cfg.model_type))

    logging.info("Initializing checkpoint directory and dataset...")
    # Per-seed checkpoint directory, deterministic so all runs live under one multiseed dir
    cfg.checkpoint_dir = checkpoint_dir = os.path.join(base_dir, f"seed{seed}")
    log_dir = os.path.join(checkpoint_dir, "logs")
    weight_dir = os.path.join(checkpoint_dir, "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)
    cfg.save(cfg)

    train_ds, val_ds = build_train_test_dataset(cfg)
    logging.info("Initializing trainer...")

    if getattr(cfg, "use_class_weights", False):
        cfg.class_weights = _compute_class_weights(
            [sample[2] for sample in train_ds.dataset.data_list], cfg.num_classes
        )
        logging.info(f"Computed class weights from training split: {cfg.class_weights}")

    try:
        criterion = getattr(losses, cfg.loss_type)(cfg)
        criterion.to(device)
    except AttributeError:
        raise NotImplementedError("Loss {} is not implemented".format(cfg.loss_type))

    try:
        trainer = getattr(Trainer, cfg.trainer)(
            cfg=cfg,
            network=network,
            criterion=criterion,
            log_dir=cfg.checkpoint_dir,
        )
    except AttributeError:
        raise NotImplementedError("Trainer {} is not implemented".format(cfg.trainer))

    logging.info("Start training...")
    optimizer = optims.get_optim(cfg, network)
    lr_scheduler = _build_lr_scheduler(cfg, optimizer)

    callbacks = _build_callbacks(cfg, weight_dir)

    if cfg.resume:
        trainer.load_all_states(cfg.resume_path)

    trainer.compile(optimizer=optimizer, scheduler=lr_scheduler)
    trainer.fit(train_ds, cfg.num_epochs, eval_data=val_ds, callbacks=callbacks)
    _log_learned_beta(network)

    logging.info(f"Run seed={seed} training finished, running evaluation ...")
    metrics = evaluate_best(cfg, checkpoint_dir, eval_sets)
    return metrics


def train_one_fold(
    cfg: Config,
    fold_idx: int,
    n_folds: int,
    fold_seed: int,
    val_ratio: float,
    base_dir: str,
    seed: int = None,
    unit: str = None,
):
    """Train CF-GCA on one fold and evaluate on that fold's held-out part.

    Args:
        fold_idx: Zero-based fold index.
        n_folds: Total number of folds.
        fold_seed: Seed controlling the fold assignment (session/speaker order).
        val_ratio: Fraction of the fold's training data held out for model
            selection (carved from the training folds only, never from test).
        base_dir: Directory holding one sub-directory per (fold, seed) run.
        seed: Training seed. Defaults to ``fold_seed + fold_idx``.
        unit: Sub-directory / CSV label. Defaults to ``fold{fold_idx}``.
    """
    if seed is None:
        seed = fold_seed + fold_idx
    unit = unit or f"fold{fold_idx}"
    set_seed(seed)
    # Augmentation stream seed (recorded in cfg.log): distinct per (fold, seed).
    cfg.train_aug_seed = seed * 1000 + fold_idx
    logging.info(f"Initializing model ({unit}, n_folds={n_folds})...")
    try:
        network = getattr(networks, cfg.model_type)(cfg)
        network.to(device)
    except AttributeError:
        raise NotImplementedError("Model {} is not implemented".format(cfg.model_type))

    cfg.checkpoint_dir = checkpoint_dir = os.path.join(base_dir, unit)
    log_dir = os.path.join(checkpoint_dir, "logs")
    weight_dir = os.path.join(checkpoint_dir, "weights")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)
    cfg.save(cfg)

    train_loader, val_loader, test_loader = build_cv_fold_datasets(
        cfg, fold_idx, n_folds, fold_seed=fold_seed, val_ratio=val_ratio
    )
    logging.info(f"{unit}: train={len(train_loader.dataset)} "
                 f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    if getattr(cfg, "use_class_weights", False):
        cfg.class_weights = _compute_class_weights(
            [sample[2] for sample in train_loader.dataset.data_list], cfg.num_classes
        )
        logging.info(
            f"Computed class weights from fold training split: {cfg.class_weights}"
        )

    try:
        criterion = getattr(losses, cfg.loss_type)(cfg)
        criterion.to(device)
    except AttributeError:
        raise NotImplementedError("Loss {} is not implemented".format(cfg.loss_type))

    try:
        trainer = getattr(Trainer, cfg.trainer)(
            cfg=cfg,
            network=network,
            criterion=criterion,
            log_dir=cfg.checkpoint_dir,
        )
    except AttributeError:
        raise NotImplementedError("Trainer {} is not implemented".format(cfg.trainer))

    logging.info("Start training...")
    optimizer = optims.get_optim(cfg, network)
    lr_scheduler = _build_lr_scheduler(cfg, optimizer)

    callbacks = _build_callbacks(cfg, weight_dir)

    if cfg.resume:
        trainer.load_all_states(cfg.resume_path)

    trainer.compile(optimizer=optimizer, scheduler=lr_scheduler)
    trainer.fit(train_loader, cfg.num_epochs, eval_data=val_loader, callbacks=callbacks)
    _log_learned_beta(network)

    logging.info(f"{unit}: training finished (seed={seed}), evaluating held-out fold ...")
    ckpt_path, all_state_dict = _find_best_checkpoint(checkpoint_dir)
    if ckpt_path is None:
        logging.error(
            f"No checkpoint found under {checkpoint_dir}/weights, {unit} skipped."
        )
        return {}
    metrics = evaluate_loader(cfg, ckpt_path, test_loader, all_state_dict=all_state_dict)
    logging.info(
        f"[{unit}] UW_ACC={metrics['UW_ACC']} "
        f"ACC={metrics['ACC']} MACRO_F1={metrics['MACRO_F1']}"
    )
    return metrics


def _collect_metric_keys(per_seed_results, eval_sets):
    """Return the ordered list of metric keys (union across sets/runs)."""
    keys = []
    for set_name in eval_sets:
        for run in per_seed_results:
            for k in run.get(set_name, {}).keys():
                if k not in keys:
                    keys.append(k)
    return keys


def _write_results_csv(csv_path, units, per_unit_results, eval_sets, unit_name="seed"):
    """Write one CSV row per unit (seed or fold) with all metric columns."""
    metric_keys = _collect_metric_keys(per_unit_results, eval_sets)
    fieldnames = [unit_name]
    for set_name in eval_sets:
        for k in metric_keys:
            fieldnames.append(f"{set_name}/{k}")
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for unit, run in zip(units, per_unit_results):
            row = {unit_name: unit}
            for set_name in eval_sets:
                for k in metric_keys:
                    row[f"{set_name}/{k}"] = run.get(set_name, {}).get(k, "")
            writer.writerow(row)


def _write_summary(summary_path, units, per_unit_results, eval_sets, unit_name="seed"):
    metric_keys = _collect_metric_keys(per_unit_results, eval_sets)
    lines = []
    lines.append("=" * 70)
    lines.append(f"Multi-{unit_name} training summary")
    lines.append(f"Units: {units}")
    lines.append(f"Eval sets: {eval_sets}")
    lines.append("=" * 70)

    for set_name in eval_sets:
        lines.append("")
        lines.append(f"### {set_name} ###")
        lines.append(
            f"{'metric':<14}" + "".join([f"{unit_name}{u:<6}" for u in units]) + "mean±std"
        )
        for k in metric_keys:
            vals = [run.get(set_name, {}).get(k, np.nan) for run in per_unit_results]
            arr = np.array(vals, dtype=float)
            mean = float(np.nanmean(arr))
            std = float(np.nanstd(arr, ddof=0))
            row = f"{k:<14}"
            for v in vals:
                row += f"{v:<10.2f}"
            row += f"{mean:.2f}±{std:.2f}"
            lines.append(row)

    lines.append("")
    lines.append("=" * 70)
    lines.append("Mean ± Std (overall)")
    lines.append("=" * 70)
    for set_name in eval_sets:
        lines.append(f"\n[{set_name}]")
        for k in metric_keys:
            arr = np.array(
                [run.get(set_name, {}).get(k, np.nan) for run in per_unit_results],
                dtype=float,
            )
            mean = float(np.nanmean(arr))
            std = float(np.nanstd(arr, ddof=0))
            lines.append(f"  {k:<14}: {mean:.2f} ± {std:.2f}")

    text = "\n".join(lines)
    with open(summary_path, "w") as f:
        f.write(text + "\n")
    return text


def run_multi_seed(cfg: Config, seeds, eval_sets):
    """Run training across multiple seeds and aggregate mean ± std."""
    multiseed_dir = os.path.join(
        os.path.abspath(cfg.checkpoint_dir),
        cfg.name,
        datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "_multiseed",
    )
    os.makedirs(multiseed_dir, exist_ok=True)

    # Combined log: a FileHandler on the root logger captures all logging
    # output (including trainer.py's "Training" logger via propagation).
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    combined_log_path = os.path.join(multiseed_dir, "multi_seed.log")
    combined_handler = logging.FileHandler(combined_log_path)
    combined_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root_logger.addHandler(combined_handler)

    # Ensure a console handler exists on root for live output.
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root_logger.handlers
    ):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        root_logger.addHandler(console_handler)

    logging.info(f"Multi-seed run directory: {multiseed_dir}")
    logging.info(f"Seeds: {seeds}")
    logging.info(f"Eval sets: {eval_sets}")

    # Save config snapshot at the top level.
    # cfg.save() writes cfg.log into cfg.checkpoint_dir, so point it at multiseed_dir.
    # train_one_run later reassigns cfg.checkpoint_dir to {multiseed_dir}/seed{i}.
    cfg.checkpoint_dir = multiseed_dir
    cfg.save(cfg)

    per_seed_results = []
    for idx, seed in enumerate(seeds):
        logging.info("=" * 70)
        logging.info(f"[{idx + 1}/{len(seeds)}] Starting run with seed={seed}")
        logging.info("=" * 70)
        reset_training_logger()
        metrics = train_one_run(cfg, seed, base_dir=multiseed_dir, eval_sets=eval_sets)
        per_seed_results.append(metrics)

        # Incremental CSV write so partial progress is preserved on crash
        csv_path = os.path.join(multiseed_dir, "results_per_seed.csv")
        _write_results_csv(csv_path, seeds[: idx + 1], per_seed_results, eval_sets)

    # Final aggregation
    csv_path = os.path.join(multiseed_dir, "results_per_seed.csv")
    _write_results_csv(csv_path, seeds, per_seed_results, eval_sets)

    summary_path = os.path.join(multiseed_dir, "summary.txt")
    summary_text = _write_summary(summary_path, seeds, per_seed_results, eval_sets)

    logging.info("=" * 70)
    logging.info("All seeds finished. Summary (mean ± std):")
    logging.info("\n" + summary_text)
    logging.info(f"Results CSV : {csv_path}")
    logging.info(f"Summary file: {summary_path}")
    logging.info(f"Combined log: {combined_log_path}")

    root_logger.removeHandler(combined_handler)
    combined_handler.close()
    return multiseed_dir, per_seed_results


def _summarise_cv(units, per_unit_results):
    """Aggregate K-fold results: per-fold mean over seeds, then mean ± std over folds.

    For a session-disjoint protocol the mean ± std **over folds** is the number
    to report (fold means are the independent units); averaging over all
    fold × seed runs would understate the between-session variance.
    """
    by_fold = {}
    for unit, run in zip(units, per_unit_results):
        fold = unit.split("_seed")[0]
        uw = run.get("test.pkl", {}).get("UW_ACC")
        f1 = run.get("test.pkl", {}).get("MACRO_F1")
        if uw is None:
            continue
        by_fold.setdefault(fold, {"uw": [], "f1": []})
        by_fold[fold]["uw"].append(uw)
        if f1 is not None:
            by_fold[fold]["f1"].append(f1)

    if not by_fold:
        return ""

    lines = ["", "Per-fold means (averaged over training seeds):"]
    for fold in sorted(by_fold):
        uw = np.array(by_fold[fold]["uw"], dtype=float)
        lines.append(
            "  {:<18} UW_ACC {:.2f} (n={} seeds)".format(fold, uw.mean(), len(uw))
        )

    fold_uw = np.array([np.mean(v["uw"]) for v in by_fold.values()], dtype=float)
    lines.append("")
    lines.append(
        "Across folds: UW_ACC {:.2f} ± {:.2f} (mean ± std over {} folds)".format(
            fold_uw.mean(), fold_uw.std(ddof=1) if len(fold_uw) > 1 else 0.0, len(fold_uw)
        )
    )
    fold_f1 = [np.mean(v["f1"]) for v in by_fold.values() if v["f1"]]
    if fold_f1:
        arr = np.array(fold_f1, dtype=float)
        lines.append(
            "              MACRO_F1 {:.2f} ± {:.2f}".format(
                arr.mean(), arr.std(ddof=1) if len(arr) > 1 else 0.0
            )
        )
    return "\n".join(lines)


def _completed_units(cv_dir):
    """Return ``{unit: metrics}`` for runs already evaluated in ``cv_dir``.

    Used by ``--skip_existing`` so a long cross-validation job can be resumed
    after a preemption: units listed in ``results_per_fold.csv`` are not
    retrained, their metrics are simply carried over.
    """
    path = os.path.join(cv_dir, "results_per_fold.csv")
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            unit = row.get("run")
            if not unit:
                continue
            # Directories produced before the unit names became seed-explicit
            # used "fold3"; normalise them to "fold3_seed0" so seeds can be
            # added incrementally with --skip_existing.
            if "_seed" not in unit and unit.startswith("fold"):
                unit = unit + "_seed0"
            metrics = {}
            for key, value in row.items():
                if key == "run" or value in ("", None):
                    continue
                if "/" in key:
                    try:
                        metrics[key.split("/", 1)[1]] = float(value)
                    except ValueError:
                        continue
            done[unit] = metrics
    return done


def run_cv(cfg: Config, n_folds: int, fold_seed: int, val_ratio: float, seeds=(0,),
           cv_dir: str = None, skip_existing: bool = False):
    """Run K-fold cross-validation and aggregate mean ± std.

    With ``cfg.cv_group_by = "session"`` and ``n_folds == 5`` on IEMOCAP this is
    leave-one-session-out, i.e. the session-disjoint protocol; each fold is
    trained with every seed in ``seeds`` and evaluated on the held-out fold.
    """
    seeds = tuple(seeds) if seeds else (0,)
    if cv_dir is None:
        cv_dir = os.path.join(
            os.path.abspath(cfg.checkpoint_dir),
            cfg.name,
            datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            + f"_cv{n_folds}folds_seed{seeds[0]}x{len(seeds)}",
        )
    cv_dir = os.path.abspath(cv_dir)
    os.makedirs(cv_dir, exist_ok=True)
    done_units = _completed_units(cv_dir) if skip_existing else {}

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    combined_log_path = os.path.join(cv_dir, "cv.log")
    combined_handler = logging.FileHandler(combined_log_path)
    combined_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root_logger.addHandler(combined_handler)
    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root_logger.handlers
    ):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        root_logger.addHandler(console_handler)

    logging.info(f"K-fold CV directory: {cv_dir}")
    logging.info(
        f"Folds: {n_folds}, fold_seed: {fold_seed}, val_ratio: {val_ratio}, "
        f"group_by: {getattr(cfg, 'cv_group_by', 'label')}, seeds: {list(seeds)}"
    )

    cfg.checkpoint_dir = cv_dir
    cfg.save(cfg)

    units, per_unit_results = [], []
    for fold_idx in range(n_folds):
        for seed in seeds:
            unit = f"fold{fold_idx}_seed{seed}"
            logging.info("=" * 70)
            logging.info(
                f"[fold {fold_idx + 1}/{n_folds}] {unit} "
                f"(seed={seed}, group_by={getattr(cfg, 'cv_group_by', 'label')})"
            )
            logging.info("=" * 70)
            if unit in done_units:
                logging.info(
                    "[%s] already evaluated in this directory; reusing its metrics", unit
                )
                units.append(unit)
                per_unit_results.append({"test.pkl": done_units[unit]})
                continue
            reset_training_logger()
            metrics = train_one_fold(
                cfg,
                fold_idx,
                n_folds,
                fold_seed,
                val_ratio,
                base_dir=cv_dir,
                seed=seed,
                unit=unit,
            )
            units.append(unit)
            per_unit_results.append({"test.pkl": metrics})

            csv_path = os.path.join(cv_dir, "results_per_fold.csv")
            _write_results_csv(
                csv_path, units, per_unit_results, ["test.pkl"], unit_name="run"
            )

    csv_path = os.path.join(cv_dir, "results_per_fold.csv")
    _write_results_csv(csv_path, units, per_unit_results, ["test.pkl"], unit_name="run")
    summary_path = os.path.join(cv_dir, "summary.txt")
    summary_text = _write_summary(
        summary_path, units, per_unit_results, ["test.pkl"], unit_name="run"
    )
    cv_aggregate = _summarise_cv(units, per_unit_results)

    logging.info("=" * 70)
    logging.info(f"All folds finished. Summary (mean ± std over runs):")
    logging.info("\n" + summary_text)
    if cv_aggregate:
        logging.info(cv_aggregate)
        with open(summary_path, "a") as f:
            f.write("\n" + cv_aggregate + "\n")
    logging.info(f"Results CSV : {csv_path}")
    logging.info(f"Summary file: {summary_path}")
    logging.info(f"Combined log: {combined_log_path}")

    root_logger.removeHandler(combined_handler)
    combined_handler.close()
    return cv_dir, units, per_unit_results


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-cfg", "--config", type=str, default="../src/configs/iemocap_cv.py")
    parser.add_argument(
        "--num_seeds", type=int, default=1, help="Number of seeds to train (default 5)."
    )
    parser.add_argument(
        "--seed_base", type=int, default=0, help="Starting seed value (default 0)."
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated explicit seed list, e.g. '0,1,2,3,4'. Overrides --num_seeds/--seed_base.",
    )
    parser.add_argument(
        "--eval_sets",
        type=str,
        default="test.pkl",
        help="Comma-separated datasets for final evaluation (default 'val.pkl,test.pkl').",
    )
    parser.add_argument(
        "--k_folds",
        type=int,
        default=None,
        help="Number of folds; overrides cfg.cv_folds when given (>=2 enables CV).",
    )
    parser.add_argument(
        "--fold_seed",
        type=int,
        default=0,
        help="Seed for the stratified fold assignment (default 0).",
    )
    parser.add_argument(
        "--cv_val_ratio",
        type=float,
        default=0.1,
        help="Fraction of the fold training data held out as validation (default 0.1).",
    )
    parser.add_argument(
        "--cv_dir",
        type=str,
        default=None,
        help="Reuse this directory for the K-fold run instead of a timestamped one "
        "(makes a long job resumable: combine with --skip_existing).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip fold/seed units that already have a row in results_per_fold.csv.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model class name to train, overrides cfg.model_type (e.g. CFGCA, MemoCMT).",
    )
    parser.add_argument(
        "--cv_group_by",
        type=str,
        default=None,
        choices=["auto", "session", "speaker", "label"],
        help="Override cfg.cv_group_by: 'session' = leave-one-session-out, "
        "'speaker' = leave-one-speaker-out, 'label' = stratified utterance-level.",
    )
    return parser.parse_args()


def _resolve_seeds(args):
    if args.seeds is not None:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]
        if not seeds:
            raise ValueError("--seeds must contain at least one integer.")
        return seeds
    return list(range(args.seed_base, args.seed_base + args.num_seeds))


def _load_config(args):
    cfg: Config = get_options(args.config)
    if cfg.resume and cfg.cfg_path is not None:
        resume = cfg.resume
        resume_path = cfg.resume_path
        cfg.load(cfg.cfg_path)
        cfg.resume = resume
        cfg.resume_path = resume_path
    return cfg


if __name__ == "__main__":
    args = arg_parser()
    seeds = _resolve_seeds(args)
    eval_sets = [s.strip() for s in args.eval_sets.split(",") if s.strip() != ""]
    cfg = _load_config(args)

    if args.model:
        cfg.model_type = args.model
    if args.cv_group_by:
        cfg.cv_group_by = args.cv_group_by

    # Precedence: explicit --k_folds > cfg.cv_folds > single-run (1).
    k_folds = args.k_folds if args.k_folds is not None else getattr(cfg, "cv_folds", 1)
    k_folds = 1 if k_folds is None else int(k_folds)
    if k_folds >= 2:
        run_cv(
            cfg,
            k_folds,
            args.fold_seed,
            args.cv_val_ratio,
            seeds=seeds,
            cv_dir=args.cv_dir,
            skip_existing=args.skip_existing,
        )
        sys.exit(0)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if len(seeds) >= 2:
        run_multi_seed(cfg, seeds, eval_sets)
    else:
        # Single-seed path: backward compatible with the original single-run training.
        seed = seeds[0]
        base_dir = os.path.join(os.path.abspath(cfg.checkpoint_dir), cfg.name)
        os.makedirs(base_dir, exist_ok=True)
        train_one_run(
            cfg,
            seed=seed,
            base_dir=base_dir,
            eval_sets=eval_sets,
        )
