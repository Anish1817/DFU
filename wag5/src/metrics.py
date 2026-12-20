"""
Evaluation metrics matching Section 3.5 of DFU-MambaKAN paper:
- Accuracy (Equation 6)
- Macro-Precision, Macro-Recall, Macro-F1 (Equations 7-9)
- One-vs-Rest Macro AUC-ROC
- Confusion Matrix
- Per-class Precision, Recall, F1
"""

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from typing import Dict, Any, List, Optional, Tuple


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute full suite of classification metrics.
    """
    num_classes = len(np.unique(y_true)) if len(y_prob.shape) == 1 else y_prob.shape[1]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    acc = float(accuracy_score(y_true, y_pred))

    # Macro-averaged metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # Per-class metrics
    p_per, r_per, f1_per, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    per_class_metrics = {}
    for i, name in enumerate(class_names):
        if i < len(p_per):
            per_class_metrics[name] = {
                "precision": float(p_per[i]),
                "recall": float(r_per[i]),
                "f1": float(f1_per[i]),
                "support": int(support[i]),
            }

    # One-vs-rest macro AUC-ROC
    try:
        if num_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1] if y_prob.ndim == 2 else y_prob))
        else:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception as e:
        auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy": acc,
        "macro_f1": float(f1_macro),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_auc": auc,
        "per_class": per_class_metrics,
        "confusion_matrix": cm,
    }


def measure_latency(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    warmup_runs: int = 5,
    test_runs: int = 50,
) -> float:
    """
    Measure single-image inference latency (ms) matching Section 3.5 & Table 5.
    """
    model.eval()
    dummy_input = torch.randn(*input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(test_runs):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
    end_time = time.perf_counter()

    mean_latency_ms = ((end_time - start_time) / test_runs) * 1000.0
    return mean_latency_ms
