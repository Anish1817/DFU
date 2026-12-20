"""
Baseline model definitions matching Table 2 & Table 4 of DFU-MambaKAN paper:
1. EfficientNet-B0 (ImageNet pretrained, 4.01M params)
2. MobileNetV3-Small (ImageNet pretrained, 1.52M params)
3. ResNet50 (ImageNet pretrained, 23.52M params)
4. ViT-Tiny (vit_tiny_patch16_224, ImageNet pretrained, 5.53M params)
"""

import torch
import torch.nn as nn
import torchvision.models as models
import timm
from typing import Optional


def get_baseline_model(
    model_name: str,
    num_classes: int = 4,
    pretrained: bool = True,
) -> nn.Module:
    """
    Factory function for baseline models evaluated in the paper.
    """
    model_name_lower = model_name.lower().replace("-", "_")

    if "efficientnet_b0" in model_name_lower:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif "mobilenetv3_small" in model_name_lower:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif "resnet50" in model_name_lower:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif "vit_tiny" in model_name_lower:
        # Paper uses ViT-Tiny with 5.53M parameters and 16x16 patch size
        model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=num_classes,
        )

    else:
        raise ValueError(
            f"Unknown baseline model: {model_name}. Supported: "
            "['efficientnet_b0', 'mobilenetv3_small', 'resnet50', 'vit_tiny']"
        )

    return model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
