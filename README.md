# Medical Imaging with Vision Transformers

A progressive learning repository for applying Vision Transformers (ViT) and related architectures to medical image analysis.

Background: coming from CNNs and ImageNet pretraining for medical classification. This repo builds up ViT skills from scratch in the medical imaging domain.

## Roadmap

| # | Topic | Dataset | Status |
|---|-------|---------|--------|
| 01 | ViT from scratch — classification | PathMNIST (MedMNIST) | ✅ |
| 02 | Pretrained ViT fine-tuning | MedMNIST multi-dataset | 🔜 |
| 03 | ViT for segmentation (SegFormer / TransUNet) | TBD | 🔜 |
| 04 | Self-supervised pretraining (MAE / DINO) | TBD | 🔜 |
| 05 | Contrastive learning (MoCo / SimCLR) | TBD | 🔜 |
| 06 | Multi-modal (image + report) | TBD | 🔜 |
| 07 | RAG / LLM integration | TBD | 🔜 |

## Setup

```bash
pip install -r requirements.txt
```

## 01 — ViT from Scratch on PathMNIST

Trains a small ViT (timm's `vit_small_patch16_224`) **from random init** on PathMNIST — a 9-class colorectal tissue classification task using H&E-stained histology patches.

**Concepts:** patch embedding, positional encoding, multi-head self-attention, [CLS] token.

```bash
python 01_vit_medmnist/train.py
```

Key arguments:
| Arg | Default | Description |
|-----|---------|-------------|
| `--epochs` | 20 | Training epochs |
| `--batch-size` | 64 | Batch size |
| `--lr` | 1e-4 | Learning rate (AdamW) |
| `--img-size` | 224 | Input resolution |
| `--dataset` | pathmnist | Any MedMNIST key |

Metrics reported: cross-entropy loss, balanced accuracy, macro AUC (OvR).
