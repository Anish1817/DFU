"""
Class-weighted Focal Loss matching Equation 10 of DFU-MambaKAN paper:
FL(pt) = - alpha_t * (1 - pt)^gamma * log(pt)
where alpha_t = wc is inverse-frequency weight computed from the training split only:
wc = N_train / (C * nc_train)
gamma = 2.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ClassWeightedFocalLoss(nn.Module):
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        eps: float = 1e-7,
        reduction: str = "mean",
    ):
        """
        Args:
            class_weights: 1D Tensor of shape [C] containing wc for each class.
            gamma: Focal focusing parameter (paper uses gamma=2.0).
            eps: Epsilon to avoid log(0).
            reduction: 'mean' or 'sum' or 'none'.
        """
        super().__init__()
        self.gamma = gamma
        self.eps = eps
        self.reduction = reduction
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted raw logits of shape [B, C].
            targets: Ground truth class indices of shape [B].
        """
        # Softmax probabilities
        probs = F.softmax(logits, dim=-1)  # [B, C]
        log_probs = F.log_softmax(logits, dim=-1)  # [B, C]

        # Gather pt and log(pt) for true target class
        target_probs = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B]
        target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B]

        # Focal modulating factor: (1 - pt)^gamma
        focal_weight = torch.pow(1.0 - target_probs.clamp(min=self.eps, max=1.0 - self.eps), self.gamma)

        # Loss without class weight
        loss = -focal_weight * target_log_probs

        # Apply class weight alpha_t = wc if provided
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            target_weights = weights.gather(dim=0, index=targets)
            loss = target_weights * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_inverse_frequency_weights(train_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Compute wc = N_train / (C * nc_train) strictly according to Section 3.2 of the paper.
    """
    total_samples = len(train_labels)
    class_counts = torch.bincount(train_labels, minlength=num_classes).float()
    # Avoid div by zero if any class has 0 samples
    class_counts = torch.clamp(class_counts, min=1.0)
    weights = total_samples / (num_classes * class_counts)
    return weights
