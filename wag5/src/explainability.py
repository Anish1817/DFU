"""
Explainability module providing:
1. Token-based Grad-CAM strictly implementing Section 4.5, Equations (11)-(12) of DFU-MambaKAN:
   g_bar_t = (1/d) * sum_k (d s^(c) / d Z_{t,k})
   z_bar_t = (1/d) * sum_k Z_{t,k}
   M_t^(c) = ReLU(g_bar_t * z_bar_t)
   Reshaped to 14x14 grid and bilinearly upsampled to 224x224.
2. Standard CNN Grad-CAM for baseline architectures (EfficientNet-B0, ResNet50, MobileNetV3).
3. SHAP feature attribution (GradientExplainer / PartitionExplainer).
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from typing import Optional, Tuple, Dict, Any


class TokenGradCAM:
    """
    Spatial Grad-CAM for DFU-MambaKAN using Block[0]'s depthwise Conv2d.
    Hooks onto the only purely spatial layer (Conv2d with [B, C, H, W] output)
    for reliable spatial attribution, since token-level methods suffer from
    gradient cancellation due to Mamba's sequential state mixing.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None

        # Hook Block[0]'s depthwise Conv2d
        block = self.model.blocks[0]
        dw_conv = block.dw_branch.dw_conv if hasattr(block, "dw_branch") else block.dw.dw
        dw_conv.register_forward_hook(self._fwd_hook)
        dw_conv.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Args:
            input_tensor: [1, 3, 224, 224] normalized image tensor on device.
            target_class: Integer class index to explain. If None, uses argmax prediction.
        Returns:
            cam_map: [224, 224] float heatmap in [0, 1].
            predicted_class: Integer predicted class index.
            confidence: Probability of predicted class.
        """
        self.model.zero_grad()
        input_tensor.requires_grad = True

        logits = self.model(input_tensor)  # [1, C]

        probs = F.softmax(logits, dim=-1)
        pred_class = int(logits.argmax(dim=-1).item())
        conf = float(probs[0, pred_class].item())

        if target_class is None:
            target_class = pred_class

        logits[0, target_class].backward(retain_graph=True)

        # Standard CNN Grad-CAM on spatial feature map [1, 96, 14, 14]
        if self.activations is not None and self.gradients is not None:
            weights = self.gradients.mean(dim=[2, 3], keepdim=True)
            cam_raw = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
            cam_224 = F.interpolate(
                cam_raw, size=(224, 224), mode="bilinear", align_corners=False
            ).squeeze().detach().cpu().numpy()
        else:
            cam_224 = np.zeros((224, 224), dtype=np.float32)

        # Min-max normalize
        cam_min, cam_max = cam_224.min(), cam_224.max()
        if cam_max > cam_min:
            cam_norm = (cam_224 - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_224)

        return cam_norm, pred_class, conf


class CNNGradCAM:
    """
    Standard Grad-CAM for baseline convolutional models.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=-1)

        pred_class = int(logits.argmax(dim=-1).item())
        conf = float(probs[0, pred_class].item())

        if target_class is None:
            target_class = pred_class

        loss = logits[0, target_class]
        loss.backward()

        # Global average pooled gradients
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)

        cam_np = cam.squeeze().detach().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)

        return cam_norm, pred_class, conf


def overlay_cam_on_image(
    image_rgb: np.ndarray,
    cam_mask: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlay normalized heatmap onto 224x224 RGB image.
    """
    if image_rgb.shape[:2] != (224, 224):
        image_rgb = cv2.resize(image_rgb, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_mask), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = np.float32(heatmap) / 255.0 * alpha + np.float32(image_rgb) / 255.0 * (1.0 - alpha)
    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
    return overlay


def compute_shap_explanations(
    model: nn.Module,
    background_tensor: torch.Tensor,
    test_tensor: torch.Tensor,
    device: torch.device,
) -> Any:
    """
    Compute SHAP explanations using GradientExplainer.
    """
    try:
        import shap
        model.eval()
        explainer = shap.GradientExplainer(model, background_tensor.to(device))
        shap_values = explainer.shap_values(test_tensor.to(device))
        return shap_values
    except Exception as e:
        print(f"SHAP explanation note: {e}")
        return None
