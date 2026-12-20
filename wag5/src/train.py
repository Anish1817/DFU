"""
Unified training and evaluation pipeline for wag5 matching the DFU-MambaKAN paper:
- Unified downstream training protocol (Table 2):
  * AdamW optimizer (lr = 3e-4, weight_decay = 0.05)
  * CosineAnnealingLR scheduler over 25 epochs
  * Class-weighted Focal Loss (gamma = 2.0) with inverse-frequency weights
  * Batch size 128 (Stage 2) / 32 (Stage 1)
  * 25 epochs fixed schedule
  * Image resolution 224x224
  * Training augmentations: HFlip, +/-15° rotation, ColorJitter(0.2, 0.2, 0.2, 0)
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pathlib import Path
from typing import Optional

# Local imports
from .config import PaperConfig
from .dataset import create_dataloaders
from .loss import ClassWeightedFocalLoss
from .models import get_baseline_model, get_dfu_mambakan, count_parameters
from .metrics import compute_metrics, measure_latency


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    for images, labels, _ in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    class_names=None,
):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    for images, labels, _ in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(dataloader))
    metrics = compute_metrics(
        y_true=np.array(all_targets),
        y_pred=np.array(all_preds),
        y_prob=np.array(all_probs),
        class_names=class_names,
    )
    metrics["loss"] = avg_loss
    return metrics


def train_experiment(
    model_name: str = "dfu_mambakan",
    task: str = "stage2_wagner",
    epochs: int = 25,
    batch_size: Optional[int] = None,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    focal_gamma: float = 2.0,
    manifest_csv: Optional[str] = None,
    checkpoint_dir: str = "wag5/checkpoints",
    results_dir: str = "wag5/results",
    num_workers: int = 4,
    device_str: Optional[str] = None,
    base_dir: str = "",
):
    cfg = PaperConfig()
    cfg.task = task
    cfg.model_name = model_name
    cfg.epochs = epochs
    cfg.lr = lr
    cfg.weight_decay = weight_decay
    cfg.focal_gamma = focal_gamma

    if batch_size is not None:
        cfg.batch_size = batch_size
    else:
        cfg.batch_size = 128 if task == "stage2_wagner" else 32

    if task == "stage2_wagner":
        cfg.num_classes = 4
        cfg.class_names = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]
        if manifest_csv is None:
            manifest_csv = cfg.stage2_manifest
    else:
        cfg.num_classes = 2
        cfg.class_names = ["Normal", "Abnormal"]
        if manifest_csv is None:
            manifest_csv = cfg.stage1_manifest

    # Determine device
    if device_str is not None:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for experiment: {model_name} on {task}")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Create dataloaders
    print(f"Loading data from: {manifest_csv}")
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        manifest_csv=manifest_csv,
        task=task,
        batch_size=cfg.batch_size,
        img_size=cfg.img_size,
        num_workers=num_workers,
        base_dir=base_dir,
    )
    print(f"Inverse frequency training class weights (wc): {class_weights.tolist()}")

    # 2. Instantiate Model
    if model_name.lower() == "dfu_mambakan":
        model = get_dfu_mambakan(num_classes=cfg.num_classes)
    else:
        model = get_baseline_model(
            model_name=model_name,
            num_classes=cfg.num_classes,
            pretrained=True,
        )

    model = model.to(device)
    params_count = count_parameters(model)
    print(f"Model: {model_name} | Trainable Parameters: {params_count:,} ({params_count/1e6:.2f}M)")

    # 3. Criterion, Optimizer, Scheduler
    criterion = ClassWeightedFocalLoss(
        class_weights=class_weights.to(device),
        gamma=cfg.focal_gamma,
    )
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=0)

    # 4. Training Loop
    best_val_f1 = -1.0
    best_epoch = -1
    best_ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_{task}_best.pth")
    history = []

    print(f"\n--- Starting {cfg.epochs}-Epoch Training ({cfg.batch_size} batch size, AdamW lr={cfg.lr}) ---")
    start_total_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        val_metrics = evaluate(model, val_loader, criterion, device, class_names=cfg.class_names)
        epoch_time = time.time() - epoch_start

        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["macro_f1"]
        val_loss = val_metrics["loss"]

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "model_name": model_name,
                "task": task,
                "val_metrics": val_metrics,
                "config": vars(cfg),
            }, best_ckpt_path)

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch [{epoch:02d}/{cfg.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | "
            f"Val Macro-F1: {val_f1:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.1f}s"
            f"{' (★ BEST)' if is_best else ''}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "lr": current_lr,
        })

    total_train_time = time.time() - start_total_time
    print(f"\nTraining completed in {total_train_time/60:.2f} mins. Best Val Macro-F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # 5. Held-Out Test Evaluation with Best Model
    print(f"\nEvaluating Best Model Checkpoint on Held-Out Test Split...")
    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device, class_names=cfg.class_names)

    # Measure latency
    latency_ms = measure_latency(model, device=device)
    test_metrics["inference_latency_ms"] = latency_ms
    test_metrics["parameters_m"] = params_count / 1e6
    test_metrics["best_epoch"] = best_epoch
    test_metrics["training_time_seconds"] = total_train_time

    print("\n" + "=" * 50)
    print(f"TEST RESULTS — Model: {model_name} | Task: {task}")
    print("=" * 50)
    print(f"Accuracy:        {test_metrics['accuracy']*100:.2f}%")
    print(f"Macro-F1:        {test_metrics['macro_f1']:.4f}")
    print(f"Macro-Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro-Recall:    {test_metrics['macro_recall']:.4f}")
    print(f"Macro-AUC:       {test_metrics['macro_auc']:.4f}")
    print(f"Latency (1 img): {latency_ms:.2f} ms")
    print(f"Parameters:      {params_count/1e6:.2f}M")
    print("=" * 50)

    # Save results JSON
    result_file = os.path.join(results_dir, f"{model_name}_{task}_test_results.json")
    with open(result_file, "w") as f:
        json.dump({
            "model_name": model_name,
            "task": task,
            "test_metrics": test_metrics,
            "history": history,
            "config": vars(cfg),
        }, f, indent=2)
    print(f"Test results saved to: {result_file}")

    return test_metrics, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DFU-MambaKAN or Baselines")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                        choices=["efficientnet_b0", "mobilenetv3_small", "resnet50", "vit_tiny", "dfu_mambakan"])
    parser.add_argument("--task", type=str, default="stage2_wagner",
                        choices=["stage2_wagner", "stage1_screening"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--base_dir", type=str, default="")
    args = parser.parse_args()

    train_experiment(
        model_name=args.model,
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        manifest_csv=args.manifest,
        device_str=args.device,
        base_dir=args.base_dir,
    )
