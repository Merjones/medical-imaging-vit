"""
01 - ViT from scratch on MedMNIST (PathMNIST)
----------------------------------------------
Baseline: train a small Vision Transformer on a MedMNIST dataset.
No pretraining, no fancy tricks — just the raw ViT mechanics.

Dataset: PathMNIST — 9-class colorectal pathology tissue classification
         100k 28x28 RGB patches from H&E stained slides.

Usage:
    python 01_vit_medmnist/train.py

Key concepts covered:
- Patch embedding
- Positional encoding
- Multi-head self-attention
- [CLS] token classification head
"""

import argparse
import os
import sys
from datetime import datetime

import medmnist
import numpy as np
import torch
import torch.nn as nn
from medmnist import PathMNIST, INFO
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from timm import create_model
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.plotting import MetricsLogger


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="pathmnist",
                        help="MedMNIST dataset key (default: pathmnist)")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Resize input to this size (ViT expects >=224)")
    parser.add_argument("--patch-size", type=int, default=16,
                        help="ViT patch size")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--save-dir", default="./checkpoints/01_vit_medmnist")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_dataloaders(args, n_classes, n_channels):
    # Normalise with ImageNet stats — reasonable starting point even for med images
    mean = [0.485, 0.456, 0.406] if n_channels == 3 else [0.5]
    std  = [0.229, 0.224, 0.225] if n_channels == 3 else [0.5]

    train_tf = transforms.Compose([
        transforms.Resize(args.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    DataClass = getattr(medmnist, INFO[args.dataset]["python_class"])

    train_ds = DataClass(split="train", transform=train_tf,
                         download=True, root=args.data_dir)
    val_ds   = DataClass(split="val",   transform=val_tf,
                         download=True, root=args.data_dir)
    test_ds  = DataClass(split="test",  transform=val_tf,
                         download=True, root=args.data_dir)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Model — small ViT built with timm (no pretrained weights)
# ---------------------------------------------------------------------------

def build_model(n_classes, n_channels, img_size, patch_size):
    model = create_model(
        "vit_small_patch16_224",   # architecture
        pretrained=False,           # from scratch — that's the point here
        num_classes=n_classes,
        in_chans=n_channels,
        img_size=img_size,
    )
    return model


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_targets, all_preds, all_probs = [], [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, targets in tqdm(loader, leave=False,
                                  desc="train" if train else "val "):
            imgs    = imgs.to(device, non_blocking=True)
            targets = targets.squeeze(1).long().to(device, non_blocking=True)

            logits = model(imgs)
            loss   = criterion(logits, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            total_loss  += loss.item() * imgs.size(0)
            all_targets.append(targets.detach().cpu().numpy())
            all_preds.append(preds.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    all_targets = np.concatenate(all_targets)
    all_preds   = np.concatenate(all_preds)
    all_probs   = np.concatenate(all_probs)

    avg_loss = total_loss / len(all_targets)
    bal_acc  = balanced_accuracy_score(all_targets, all_preds)

    # AUC: one-vs-rest, macro average
    try:
        auc = roc_auc_score(all_targets, all_probs,
                            multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    return avg_loss, bal_acc, auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = get_args()
    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"MedMNIST version: {medmnist.__version__}")

    info       = INFO[args.dataset]
    n_classes  = len(info["label"])
    n_channels = info["n_channels"]
    task       = info["task"]
    print(f"Dataset: {args.dataset}  |  Classes: {n_classes}  |  Channels: {n_channels}  |  Task: {task}")

    train_loader, val_loader, test_loader = get_dataloaders(args, n_classes, n_channels)

    model     = build_model(n_classes, n_channels, args.img_size, args.patch_size)
    model     = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = os.path.join(args.save_dir, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    logger = MetricsLogger(run_dir)
    logger.save_config(vars(args))

    best_val_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_auc = run_epoch(model, train_loader, criterion,
                                             optimizer, device, train=True)
        vl_loss, vl_acc, vl_auc = run_epoch(model, val_loader, criterion,
                                             None,      device, train=False)
        scheduler.step()

        print(
            f"Epoch {epoch:02d}/{args.epochs}  "
            f"| train  loss={tr_loss:.4f}  bal_acc={tr_acc:.4f}  auc={tr_auc:.4f}  "
            f"| val    loss={vl_loss:.4f}  bal_acc={vl_acc:.4f}  auc={vl_auc:.4f}"
        )

        logger.log(epoch, tr_loss, tr_acc, tr_auc, vl_loss, vl_acc, vl_auc)

        if vl_auc > best_val_auc:
            best_val_auc = vl_auc
            ckpt_path = os.path.join(run_dir, "best.pth")
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "val_auc": vl_auc, "config": vars(args)}, ckpt_path)
            print(f"  -> Saved best checkpoint (val AUC={vl_auc:.4f})")

    logger.save_curves()

    # Final test evaluation
    print("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(os.path.join(run_dir, "best.pth"), map_location=device)
    model.load_state_dict(ckpt["model"])
    ts_loss, ts_acc, ts_auc = run_epoch(model, test_loader, criterion,
                                         None, device, train=False)
    print(f"Test  loss={ts_loss:.4f}  bal_acc={ts_acc:.4f}  auc={ts_auc:.4f}")
    print(f"\nRun artifacts saved to: {run_dir}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
