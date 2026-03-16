"""
Shared experiment logging utility.
Tracks per-epoch metrics and saves loss curves + config for any training script.

Usage:
    from utils.plotting import MetricsLogger

    logger = MetricsLogger(save_dir)
    logger.save_config(vars(args))

    for epoch in range(1, epochs + 1):
        ...
        logger.log(epoch, tr_loss, tr_acc, tr_auc, vl_loss, vl_acc, vl_auc)

    logger.save_curves()
"""

import json
import os

import matplotlib.pyplot as plt


class MetricsLogger:
    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history = {
            "epoch":      [],
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
            "train_auc":  [], "val_auc":  [],
        }

    def save_config(self, config: dict):
        path = os.path.join(self.save_dir, "config.json")
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    def log(self, epoch,
            tr_loss, tr_acc, tr_auc,
            vl_loss, vl_acc, vl_auc):
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(tr_loss)
        self.history["val_loss"].append(vl_loss)
        self.history["train_acc"].append(tr_acc)
        self.history["val_acc"].append(vl_acc)
        self.history["train_auc"].append(tr_auc)
        self.history["val_auc"].append(vl_auc)

    def save_curves(self):
        epochs = self.history["epoch"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        metrics = [
            ("Loss",              "train_loss", "val_loss"),
            ("Balanced Accuracy", "train_acc",  "val_acc"),
            ("Macro AUC (OvR)",   "train_auc",  "val_auc"),
        ]

        for ax, (title, train_key, val_key) in zip(axes, metrics):
            ax.plot(epochs, self.history[train_key], label="train", marker="o", markersize=3)
            ax.plot(epochs, self.history[val_key],   label="val",   marker="o", markersize=3)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.save_dir, "curves.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  -> Curves saved to {path}")
