"""Session-disjoint reproduction of MIUST under the clean protocol.

5-fold leave-one-session-out (LOSO). Best checkpoint is selected on a
validation split carved from the TRAINING sessions; the held-out session is
evaluated once, at the end, for the reported WA / UA / W-F1.

Usage (from this directory)::

    python run_miust_sd.py --config config.yml [--seed 53] [--output output]

Requires the pre-extracted features (see README.md for the download links).
"""

import argparse
import datetime
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import optim

from dataloader import train_valid_test_iemocap_dataloader
from model import Model
import utils


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.config, "r", encoding="UTF-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    if args.seed is not None:
        cfg["exp"]["seed"] = args.seed
    set_seed(cfg["exp"]["seed"])

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("MIUST_SD")

    audio_dir = cfg["exp"]["audio_dir"]
    text_dir = cfg["exp"]["text_dir"]
    iemocap_csv = cfg["exp"]["iemocap_csv"]
    batch_size = cfg["train"]["batch_size"]
    num_sess = cfg["exp"]["num_sessions"]
    val_ratio = cfg["exp"].get("val_ratio", 0.1)
    val_seed = cfg["exp"].get("val_seed", 0)

    save_root = args.output or os.path.join("output", datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(save_root, exist_ok=True)

    logger.info("Config: %s", cfg)

    wa_sum = ua_sum = macro_f1_sum = wf1_sum = 0.0
    per_fold = []
    for fold in range(1, num_sess + 1):
        logger.info("------ fold %d/%d: test session = Ses0%d ------", fold, num_sess, fold)
        train_loader, val_loader, test_loader = train_valid_test_iemocap_dataloader(
            audio_dir, text_dir, fold, batch_size, iemocap_csv, num_sess,
            val_ratio=val_ratio, val_seed=val_seed,
        )
        model = Model(cfg).to(device)
        optimizer = optim.RMSprop(model.parameters(), lr=cfg["train"]["optimizer"]["lr"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epoch"])

        test_wa, test_ua, test_macro_f1, test_wf1 = utils.train_one_fold_frame(
            logger, save_root, fold, model, train_loader, val_loader, test_loader,
            optimizer, scheduler, device, cfg,
        )
        if test_wa is None:
            logger.error("Fold %d diverged; aborting.", fold)
            return
        wa_sum += test_wa
        ua_sum += test_ua
        macro_f1_sum += test_macro_f1
        wf1_sum += test_wf1
        per_fold.append((test_wa, test_ua, test_macro_f1, test_wf1))

    logger.info("Per-fold (WA, UA, Macro-F1, W-F1): %s", per_fold)
    logger.info("Average over %d folds -> WA: %.2f%%  UA: %.2f%%  Macro-F1: %.2f%%  W-F1: %.2f%%",
                num_sess, wa_sum / num_sess, ua_sum / num_sess,
                macro_f1_sum / num_sess, wf1_sum / num_sess)

    with open(os.path.join(save_root, "results.txt"), "w") as f:
        f.write("fold\tWA\tUA(UW-ACC)\tMacro-F1\tW-F1\n")
        for i, (wa, ua, mf1, wf1) in enumerate(per_fold, 1):
            f.write(f"{i}\t{wa:.2f}\t{ua:.2f}\t{mf1:.2f}\t{wf1:.2f}\n")
        f.write(f"MEAN\t{wa_sum/num_sess:.2f}\t{ua_sum/num_sess:.2f}\t"
                f"{macro_f1_sum/num_sess:.2f}\t{wf1_sum/num_sess:.2f}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.yml")
    p.add_argument("--seed", type=int, default=None,
                   help="Override exp.seed (default: use config value, MIUST's 53)")
    p.add_argument("--output", default=None, help="Output directory")
    main(p.parse_args())
