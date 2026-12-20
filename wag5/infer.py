"""
Two-stage DFU research predictions with Grad-CAM and optional SHAP.

Stage A predicts Normal or Abnormal. Only the Abnormal class triggers
Stage B, which predicts a Wagner grade from 1 to 4. Heatmaps describe
model behavior. All outputs are for research use only.

Usage:
    python wag5/infer.py --image <path_to_image> --model <model_name> [output_folder_name]

Examples:
    # 1. Output into folder 'my_prediction':
    python wag5/infer.py --model efficientnet_b0 --image test_images/0001.jpeg my_prediction

    # 2. Output into folder 'case_006':
    python wag5/infer.py --model dfu_mambakan --image test_images/0006.jpeg case_006

    # 3. Using --out_dir flag:
    python wag5/infer.py --model efficientnet_b0 --image test_images/0001.jpeg --out_dir wag5/results/patient_01
"""

import os
import sys

# Prevent OpenBLAS / MKL / OMP memory allocation failure on systems with low free RAM
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
import math
import gc
import argparse
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import timm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
for p in [SCRIPT_DIR, PROJECT_ROOT]:
    if p and p not in sys.path:
        sys.path.insert(0, p)

STAGE_A_CLASSES = ["Normal", "Abnormal"]
STAGE_B_CLASSES = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]

RESEARCH_NOTICE = "For research use only. Do not use predictions for diagnosis or treatment."

GRADE_CLINICAL_DESCRIPTIONS = {
    "Grade 1": "Superficial ulcer not involving subcutaneous tissue",
    "Grade 2": "Deep ulcer penetrating to tendon, bone, or joint capsule without infection",
    "Grade 3": "Deep ulcer with osteomyelitis, deep abscess, or joint sepsis",
    "Grade 4": "Localized gangrene of toe(s) or forefoot",
}

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])



# =====================================================================
# Model Architecture Definitions (DFU-MambaKAN & Baselines)
# =====================================================================

class PatchEmbeddingStem(nn.Module):
    def __init__(self, in_channels: int = 3, d_model: int = 96):
        super().__init__()
        mid = d_model // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid, d_model, kernel_size=8, stride=8, padding=0, bias=True),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv2(self.conv1(x))
        return feat.flatten(2).transpose(1, 2)


class DepthwiseConvLocalBranch(nn.Module):
    def __init__(self, d_model: int = 96, kernel_size: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = W = int(math.isqrt(L))
        feat = x.transpose(1, 2).view(B, D, H, W)
        return self.act(self.dw(feat)).flatten(2).transpose(1, 2)


class MinimalMambaBlock(nn.Module):
    def __init__(self, d_model: int = 96, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=4,
            padding=3,
            groups=self.d_inner,
            bias=True
        )
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, L, _ = u.shape
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_act = F.silu(x_conv)

        x_dbl = self.x_proj(x_act)
        delta_raw, B_mat, C_mat = torch.split(x_dbl, [self.d_inner, self.d_state, self.d_state], dim=-1)

        delta = F.softplus(self.dt_proj(delta_raw))
        A = -torch.exp(self.A_log)

        h = torch.zeros(B, self.d_inner, self.d_state, device=u.device, dtype=u.dtype)
        y_list = []
        for t in range(L):
            dt_t = delta[:, t, :]
            A_bar_t = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
            xt_t = x_act[:, t, :]
            Bt_t = B_mat[:, t, :]
            dBx = (dt_t * xt_t).unsqueeze(-1) * Bt_t.unsqueeze(1)
            h = A_bar_t * h + dBx
            Ct_t = C_mat[:, t, :]
            y_t = torch.sum(h * Ct_t.unsqueeze(1), dim=-1) + self.D * xt_t
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)
        y = y * F.silu(z)
        return self.out_proj(y)


class RBFKANFeedForward(nn.Module):
    def __init__(self, d_in: int = 96, d_out: int = 96, grid_range: tuple = (-2.0, 2.0), K: int = 6, rho: float = 0.5):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.K = K
        self.rho = rho
        self.base_linear = nn.Linear(d_in, d_out, bias=True)
        self.register_buffer("grid", torch.linspace(grid_range[0], grid_range[1], K))
        self.rbf_linear = nn.Linear(d_in * K, d_out, bias=False)
        nn.init.normal_(self.rbf_linear.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        diff = x.unsqueeze(-1) - self.grid.view(1, 1, 1, self.K)
        rbf_basis = torch.exp(-(diff ** 2) / (2.0 * (self.rho ** 2)))
        B, L, Din, K = rbf_basis.shape
        rbf_out = self.rbf_linear(rbf_basis.view(B, L, Din * K))
        return base_out + rbf_out


class MLPFeedForward(nn.Module):
    def __init__(self, d_model: int = 96, expansion: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * expansion),
            nn.GELU(),
            nn.Linear(d_model * expansion, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridBlock(nn.Module):
    def __init__(self, d_model: int = 96, d_state: int = 16, expand: int = 2, use_kan: bool = False, kan_k: int = 6, kan_rho: float = 0.5):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mamba = MinimalMambaBlock(d_model=d_model, d_state=d_state, expand=expand)
        self.dw = DepthwiseConvLocalBranch(d_model=d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = RBFKANFeedForward(d_in=d_model, d_out=d_model, K=kan_k, rho=kan_rho) if use_kan else MLPFeedForward(d_model=d_model, expansion=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.ln1(x)
        x = x + self.mamba(xn) + self.dw(xn)
        x = x + self.ffn(self.ln2(x))
        return x


class DFUMambaKAN(nn.Module):
    def __init__(self, num_classes: int = 4, d_model: int = 96, d_state: int = 16, expand: int = 2, num_blocks: int = 4, kan_k: int = 6, kan_rho: float = 0.5):
        super().__init__()
        self.stem = PatchEmbeddingStem(3, d_model)
        self.blocks = nn.ModuleList([
            HybridBlock(d_model, d_state, expand=expand, use_kan=(i >= 2), kan_k=kan_k, kan_rho=kan_rho)
            for i in range(num_blocks)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.last_tokens = None

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x)
        for b in self.blocks:
            tokens = b(tokens)
        self.last_tokens = tokens
        return tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        z = self.final_ln(tokens).mean(dim=1)
        return self.head(z)


# =====================================================================
# Model Architecture Factory (Direct num_classes prevents memory spike)
# =====================================================================

def build_model_architecture(model_name: str, num_classes: int = 4) -> nn.Module:
    name = model_name.lower().replace("-", "_")
    if name == "dfu_mambakan":
        return DFUMambaKAN(num_classes=num_classes)
    elif "efficientnet_b0" in name:
        return models.efficientnet_b0(num_classes=num_classes)
    elif "mobilenetv3" in name:
        return models.mobilenet_v3_small(num_classes=num_classes)
    elif "resnet50" in name:
        return models.resnet50(num_classes=num_classes)
    elif "vit_tiny" in name:
        return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}.")


# =====================================================================
# Checkpoint Resolution
# =====================================================================

def get_checkpoint_search_roots():
    return [
        os.path.join(SCRIPT_DIR, "checkpoints"),
        os.path.join(PROJECT_ROOT, "checkpoints"),
        SCRIPT_DIR,
        PROJECT_ROOT,
    ]


def _find_checkpoint(explicit_path: Optional[str], candidates: List[str]) -> Optional[str]:
    """Match only exact stage-specific filenames, with local training outputs first."""
    if explicit_path is not None:
        return explicit_path if os.path.isfile(explicit_path) else None
    for root in get_checkpoint_search_roots():
        for filename in candidates:
            path = os.path.join(root, filename)
            if os.path.isfile(path):
                return os.path.abspath(path)
    return None


def find_stage_a_checkpoint(model_name: str, explicit_path: Optional[str] = None) -> Optional[str]:
    name = model_name.lower().replace("-", "_")
    return _find_checkpoint(explicit_path, [
        f"{name}_stage1_screening_best.pth",
        f"stageA/{name}_stageA_best.pth",
        f"stageA/{name}/{name}_stageA_best.pth",
        f"{name}_stageA_best.pth",
    ])


def find_stage_b_checkpoint(model_name: str, explicit_path: Optional[str] = None) -> Optional[str]:
    name = model_name.lower().replace("-", "_")
    folder_name = "mobilenetv3" if "mobilenet" in name else name
    return _find_checkpoint(explicit_path, [
        f"{name}_stage2_wagner_best.pth",
        f"stageB/{folder_name}/{name}_best.pth",
        f"stageB/{name}_best.pth",
        f"{name}_best.pth",
    ])


def load_model(model_name: str, checkpoint_path: str, num_classes: int, device: torch.device) -> nn.Module:
    gc.collect()
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    model = build_model_architecture(model_name, num_classes=num_classes)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]

    if isinstance(model, DFUMambaKAN):
        # The local trainer and original Colab models use different branch names.
        state = {
            key.replace(".mamba_branch.", ".mamba.").replace(".dw_branch.dw_conv.", ".dw.dw."): value
            for key, value in state.items()
        }
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    del state
    gc.collect()
    return model


# =====================================================================
# High-Resolution Grad-CAM Generator (Zero Matplotlib Memory)
# =====================================================================

class GradCAMGenerator:
    def __init__(self, model: nn.Module, model_name: str, device: torch.device):
        self.model = model
        self.model_name = model_name.lower().replace("-", "_")
        self.device = device
        self.activations = []
        self.gradients = []
        self.hooks = []
        self._register_target_hook()

    def _register_target_hook(self):
        target_layer = None

        if self.model_name == "dfu_mambakan":
            # Hook Block[0]'s depthwise Conv2d — the only purely spatial layer
            block = self.model.blocks[0]
            target_layer = block.dw_branch.dw_conv if hasattr(block, "dw_branch") else block.dw.dw
        elif "efficientnet" in self.model_name:
            target_layer = self.model.features[-1]
        elif "mobilenetv3" in self.model_name:
            target_layer = self.model.features[-1]
        elif "resnet50" in self.model_name:
            target_layer = self.model.layer4[-1]
        elif "vit_tiny" in self.model_name:
            pass  # ViT uses Attention Rollout (no hooks needed)
        else:
            for _, mod in self.model.named_modules():
                if isinstance(mod, nn.Conv2d):
                    target_layer = mod

        if target_layer is not None:
            def forward_hook(module, inp, out):
                self.activations.append(out)

            def backward_hook(module, grad_in, grad_out):
                self.gradients.append(grad_out[0])

            self.hooks.append(target_layer.register_forward_hook(forward_hook))
            self.hooks.append(target_layer.register_full_backward_hook(backward_hook))

    def generate(self, image_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        self.activations.clear()
        self.gradients.clear()

        image_tensor = image_tensor.clone().detach().to(self.device)
        image_tensor.requires_grad = True

        if self.model_name == "dfu_mambakan":
            # CNN Grad-CAM on Block[0]'s depthwise Conv2d spatial feature map
            logits = self.model(image_tensor)
            pred_idx = int(logits.argmax(dim=-1).item())
            target_idx = pred_idx if target_class is None else target_class

            self.model.zero_grad()
            logits[0, target_idx].backward()

            if self.activations and self.gradients:
                act = self.activations[0]   # [1, 96, 14, 14]
                grad = self.gradients[0]    # [1, 96, 14, 14]
                weights = grad.mean(dim=[2, 3], keepdim=True)
                cam_raw = F.relu((weights * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam_raw, size=(224, 224), mode="bicubic", align_corners=False).squeeze().detach().cpu().numpy()
            else:
                cam = np.zeros((224, 224), dtype=np.float32)

        elif "vit_tiny" in self.model_name:
            # Attention Rollout — standard ViT explainability method
            with torch.no_grad():
                x = self.model.patch_embed(image_tensor)
                cls_token = self.model.cls_token.expand(x.shape[0], -1, -1)
                x = torch.cat([cls_token, x], dim=1)
                x = x + self.model.pos_embed
                x = self.model.pos_drop(x)

                all_attn = []
                for blk in self.model.blocks:
                    B, N, C = x.shape
                    xn = blk.norm1(x)
                    num_heads = blk.attn.num_heads
                    head_dim = C // num_heads
                    qkv = blk.attn.qkv(xn).reshape(B, N, 3, num_heads, head_dim)
                    qkv = qkv.permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    attn = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
                    attn = attn.softmax(dim=-1)
                    all_attn.append(attn.detach())
                    x = blk(x)

                # Rollout: multiply attention matrices across layers
                result = torch.eye(all_attn[0].shape[-1], device=self.device)
                for attn in all_attn:
                    attn_mean = attn.mean(dim=1).squeeze(0)  # avg over heads [197, 197]
                    attn_aug = 0.5 * attn_mean + 0.5 * torch.eye(attn_mean.shape[-1], device=self.device)
                    result = attn_aug @ result

                # CLS token attention to 196 patches
                cls_attn = result[0, 1:]  # [196]
                cam = cls_attn.view(1, 1, 14, 14)
                cam = F.interpolate(cam, size=(224, 224), mode="bicubic", align_corners=False)
                cam = cam.squeeze().cpu().numpy()

            # Get prediction info (separate forward)
            with torch.no_grad():
                logits = self.model(image_tensor)
            pred_idx = int(logits.argmax(dim=-1).item())

        else:
            logits = self.model(image_tensor)
            pred_idx = int(logits.argmax(dim=-1).item())
            target_idx = pred_idx if target_class is None else target_class

            self.model.zero_grad()
            logits[0, target_idx].backward()

            if self.activations and self.gradients:
                act = self.activations[0]
                grad = self.gradients[0]
                weights = grad.mean(dim=[2, 3], keepdim=True)
                cam_raw = F.relu((weights * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam_raw, size=(224, 224), mode="bicubic", align_corners=False).squeeze().detach().cpu().numpy()
            else:
                cam = np.zeros((224, 224), dtype=np.float32)

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def save_gradcam_overlay_cv2(
    raw_image_path: str,
    cam_mask: np.ndarray,
    model_name: str,
    predicted_grade: str,
    confidence: float,
    output_png_path: str,
) -> Dict[str, str]:
    """
    Saves Grad-CAM visualizations as both a combined 3-panel image AND
    separate individual images for frontend consumption.

    Saved files:
        gradcam.png      - Combined 3-panel with header banner (existing)
        original.png     - Clean original image (no labels, 256x256)
        heatmap.png      - Grad-CAM JET heatmap only (no labels, 256x256)
        overlay.png      - Blended overlay only (no labels, 256x256)

    Returns:
        Dict with keys 'gradcam', 'original', 'heatmap', 'overlay'
        mapping to absolute file paths.
    """
    raw_bgr = cv2.imread(raw_image_path)
    if raw_bgr is None:
        raw_pil = Image.open(raw_image_path).convert("RGB")
        raw_bgr = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)
    raw_bgr = cv2.resize(raw_bgr, (256, 256))

    # Smooth CAM mask & create heatmap
    cam_smooth = cv2.GaussianBlur(cam_mask, (7, 7), sigmaX=1.5, sigmaY=1.5)
    cam_smooth = np.clip(cam_smooth, 0.0, 1.0)
    cam_resized = cv2.resize(cam_smooth, (256, 256))

    heatmap_u8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    # Blend overlay
    overlay_bgr = cv2.addWeighted(raw_bgr, 0.6, heatmap_bgr, 0.4, 0)

    # --- Save separate clean images (no labels) for frontend ---
    out_dir = os.path.dirname(output_png_path)
    os.makedirs(out_dir, exist_ok=True)

    original_path = os.path.join(out_dir, "original.png")
    heatmap_path = os.path.join(out_dir, "heatmap.png")
    overlay_path = os.path.join(out_dir, "overlay.png")

    cv2.imwrite(original_path, raw_bgr)
    cv2.imwrite(heatmap_path, heatmap_bgr)
    cv2.imwrite(overlay_path, overlay_bgr)

    # --- Save combined 3-panel with labels (existing behavior) ---
    def add_label(img, title, sub=""):
        res = img.copy()
        cv2.rectangle(res, (0, 0), (256, 36), (15, 15, 15), -1)
        cv2.putText(res, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if sub:
            cv2.putText(res, sub, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 200), 1, cv2.LINE_AA)
        return res

    panel1 = add_label(raw_bgr, "Original Image", os.path.basename(raw_image_path)[:22])
    panel2 = add_label(heatmap_bgr, "Grad-CAM Saliency", model_name.upper())
    panel3 = add_label(overlay_bgr, "Grad-CAM Overlay", f"{predicted_grade} ({confidence*100:.1f}%)")

    panels_combined = np.hstack([panel1, panel2, panel3])

    # Header banner
    header = np.ones((56, 768, 3), dtype=np.uint8) * 24
    cv2.putText(header, f"STAGE B MODEL ATTRIBUTION -- {model_name.upper()}",
                (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, f"Predicted Severity: {predicted_grade} | Confidence: {confidence*100:.2f}% | Ulcer Saliency",
                (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 200), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header, panels_combined])
    cv2.imwrite(output_png_path, final_canvas)

    return {
        "gradcam": os.path.abspath(output_png_path).replace("\\", "/"),
        "original": os.path.abspath(original_path).replace("\\", "/"),
        "heatmap": os.path.abspath(heatmap_path).replace("\\", "/"),
        "overlay": os.path.abspath(overlay_path).replace("\\", "/"),
    }


# =====================================================================
# SHAP Explainability Engine (Block-Pooled Multi-Class Attributions)
# =====================================================================

def generate_shap_visualizations(
    model: nn.Module,
    tensor: torch.Tensor,
    image_path: str,
    target_output_dir: str,
    model_name: str,
    grade_idx: int,
    device: torch.device,
    grid_size: int = 14,
    nsamples: int = 35,
) -> Dict[str, str]:
    """
    Generates multi-class block-pooled SHAP visualizations (styled like shap.image_plot)
    with a clean white background, larger cohesive patch pixels (14x14 grid),
    and saves multiclass comparison, predicted-grade heatmap, and overlay.
    """
    shap_paths = {}
    try:
        import shap
        from shap.plots import colors
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Background tensor
        background = torch.zeros(1, 3, 224, 224, device=device)
        explainer = shap.GradientExplainer(model, background)
        sv_raw = explainer.shap_values(tensor, nsamples=nsamples)

        sv = np.array(sv_raw)
        if sv.ndim == 5:
            # (1, 3, 224, 224, 4) -> transpose to (1, 224, 224, 3, 4)
            sv_hwc = sv.transpose(0, 2, 3, 1, 4)
        elif isinstance(sv_raw, list):
            sv_hwc = np.stack([np.array(s).squeeze().transpose(1, 2, 0) for s in sv_raw], axis=-1)[np.newaxis]
        else:
            sv_hwc = sv.squeeze().transpose(1, 2, 0)[np.newaxis, ..., np.newaxis]

        num_classes = sv_hwc.shape[-1]

        # Raw display image
        raw_pil = Image.open(image_path).convert("RGB")
        raw_224 = raw_pil.resize((224, 224))
        img_display = np.array(raw_224).astype(np.float32) / 255.0
        gray_bg = 0.2989 * img_display[:, :, 0] + 0.5870 * img_display[:, :, 1] + 0.1140 * img_display[:, :, 2]

        # Sum across RGB channels -> [224, 224, num_classes]
        shap_2d = sv_hwc[0].sum(axis=2)

        # Block-pool into grid_size x grid_size patches (e.g., 14x14 patches = 16x16 pixels each)
        h, w, nc = shap_2d.shape
        bh, bw = h // grid_size, w // grid_size
        pooled = shap_2d[:grid_size * bh, :grid_size * bw].reshape(grid_size, bh, grid_size, bw, nc).mean(axis=(1, 3))
        upsampled = cv2.resize(pooled, (224, 224), interpolation=cv2.INTER_NEAREST)

        # Compute symmetric vmax from 99.5 percentile
        max_val = float(np.nanpercentile(np.abs(upsampled), 99.5))
        if max_val < 1e-6:
            max_val = 1e-3

        grade_labels = [STAGE_B_CLASSES[i] if i < len(STAGE_B_CLASSES) else f"Class {i}" for i in range(num_classes)]

        # Plot 1: Professional Multi-Class SHAP Image Plot (White theme, larger patches)
        fig, axes = plt.subplots(1, num_classes + 1, figsize=(3.2 * (num_classes + 1), 3.8), facecolor="white")

        # Original image on left
        axes[0].imshow(img_display)
        axes[0].set_title("Original", fontsize=12, fontweight="bold", pad=8, color="#111827")
        axes[0].axis("off")

        im = None
        for c in range(num_classes):
            ax = axes[c + 1]
            ax.imshow(gray_bg, cmap="gray", alpha=0.30, extent=(-0.5, 223.5, 223.5, -0.5))
            im = ax.imshow(
                upsampled[:, :, c],
                cmap=colors.red_transparent_blue,
                vmin=-max_val,
                vmax=max_val,
                extent=(-0.5, 223.5, 223.5, -0.5),
            )
            is_pred = (c == grade_idx)
            color = "#00aa44" if is_pred else "#1f2937"
            marker = " ✓" if is_pred else ""
            ax.set_title(
                f"{grade_labels[c]}{marker}",
                fontsize=11,
                fontweight="bold" if is_pred else "normal",
                color=color,
                pad=8,
            )
            ax.axis("off")

        fig.subplots_adjust(bottom=0.22, top=0.88, wspace=0.12)
        if im is not None:
            cb = fig.colorbar(im, ax=axes.tolist(), orientation="horizontal", aspect=40, fraction=0.035, pad=0.08)
            cb.set_label("SHAP value (feature contribution)", fontsize=10, labelpad=5, color="#374151")
            cb.ax.tick_params(colors="#374151", labelsize=9)
            cb.outline.set_visible(False)

        shap_plot_path = os.path.join(target_output_dir, "shap_multiclass.png")
        fig.savefig(shap_plot_path, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # Plot 2 & 3: Predicted-class continuous overlay & heatmap (Clinical report)
        sv_pred = sv_hwc[0, :, :, :, grade_idx].sum(axis=-1)
        shap_abs = np.abs(sv_pred)
        s_min, s_max = shap_abs.min(), shap_abs.max()
        shap_norm = (shap_abs - s_min) / (s_max - s_min) if s_max > s_min else np.zeros_like(shap_abs)

        shap_256 = cv2.resize(shap_norm.astype(np.float32), (256, 256))
        shap_u8 = np.ascontiguousarray(np.clip(shap_256 * 255, 0, 255).astype(np.uint8))
        shap_heatmap_bgr = cv2.applyColorMap(shap_u8, cv2.COLORMAP_INFERNO)

        raw_bgr = cv2.imread(image_path)
        if raw_bgr is None:
            raw_bgr = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)
        raw_bgr = cv2.resize(raw_bgr, (256, 256))
        shap_overlay_bgr = cv2.addWeighted(raw_bgr, 0.55, shap_heatmap_bgr, 0.45, 0)

        shap_heatmap_path = os.path.join(target_output_dir, "shap_heatmap.png")
        shap_overlay_path = os.path.join(target_output_dir, "shap_overlay.png")
        cv2.imwrite(shap_heatmap_path, shap_heatmap_bgr)
        cv2.imwrite(shap_overlay_path, shap_overlay_bgr)

        shap_paths = {
            "shap_multiclass": os.path.abspath(shap_plot_path).replace("\\", "/"),
            "shap_heatmap": os.path.abspath(shap_heatmap_path).replace("\\", "/"),
            "shap_overlay": os.path.abspath(shap_overlay_path).replace("\\", "/"),
        }
    except Exception as e:
        print(f"  [WARNING] SHAP generation skipped: {e}", flush=True)

    return shap_paths


# =====================================================================
# Two-Stage Pipeline (Single Image)
# =====================================================================

def run_two_stage_clinical_inference(
    image_path: str,
    model_name: str,
    target_output_dir: str,
    device: torch.device,
    enable_shap: bool = True,
    shap_samples: int = 35,
    shap_grid_size: int = 14,
) -> Dict[str, Any]:
    os.makedirs(target_output_dir, exist_ok=True)
    img_name = os.path.basename(image_path)

    raw_img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(raw_img).unsqueeze(0).to(device)

    report = {
        "image_file": img_name,
        "image_path": os.path.abspath(image_path).replace("\\", "/"),
        "model": model_name,
        "stage_a": None,
        "stage_b": None,
        "final_diagnosis": "",
        "clinical_action": "",
        "gradcam_generated": False,
        "shap_generated": False,
        "output_files": {},
    }

    # -------------------------------------------------------------
    # 1. STAGE A: SCREENING (Normal vs Abnormal)
    # -------------------------------------------------------------
    print("  [1/3] Running Stage A Screening (Normal vs Abnormal)...", flush=True)
    stage_a_ckpt = find_stage_a_checkpoint(model_name)
    if not stage_a_ckpt:
        raise FileNotFoundError(f"Stage A checkpoint for {model_name} not found in wag5/checkpoints/")

    stage_a_model = load_model(model_name, stage_a_ckpt, num_classes=2, device=device)

    with torch.no_grad():
        logits_a = stage_a_model(tensor)
        probs_a = F.softmax(logits_a, dim=-1).squeeze(0).cpu().numpy()

    del stage_a_model
    gc.collect()

    if not np.isfinite(probs_a).all():
        raise ValueError("Stage A returned non-finite probabilities")
    prob_normal = float(probs_a[0])
    prob_abnormal = float(probs_a[1])
    is_abnormal = prob_abnormal >= 0.5
    screen_pred = "Abnormal" if is_abnormal else "Normal"
    screen_conf = prob_abnormal if is_abnormal else prob_normal

    report["stage_a"] = {
        "prediction": screen_pred,
        "confidence": screen_conf,
        "confidence_pct": f"{screen_conf * 100:.2f}%",
        "probabilities": {
            "Normal": round(prob_normal, 4),
            "Abnormal": round(prob_abnormal, 4),
        },
    }

    # -------------------------------------------------------------
    # Stop after a Normal prediction and save the screening output.
    # -------------------------------------------------------------
    if not is_abnormal:
        report["stage_b"] = {
            "status": "skipped",
            "reason": "Stage A predicted the Normal class. The pipeline skipped grading.",
        }
        report["final_diagnosis"] = "Predicted class: Normal"
        report["clinical_action"] = RESEARCH_NOTICE
        report["gradcam_generated"] = False
        report["shap_generated"] = False

        json_out_path = os.path.join(target_output_dir, "prediction.json")
        with open(json_out_path, "w") as f:
            json.dump(report, f, indent=2)

        report["output_files"]["prediction_json"] = os.path.abspath(json_out_path).replace("\\", "/")
        return report

    # -------------------------------------------------------------
    # IF ABNORMAL: PROCEED TO STAGE B + GENERATE GRAD-CAM & SHAP!
    # -------------------------------------------------------------
    print("  [2/3] Running Stage B Severity Grading & Grad-CAM...", flush=True)
    stage_b_ckpt = find_stage_b_checkpoint(model_name)
    if not stage_b_ckpt:
        raise FileNotFoundError(f"Stage B checkpoint for {model_name} not found in wag5/checkpoints/")

    stage_b_model = load_model(model_name, stage_b_ckpt, num_classes=4, device=device)

    # 1. Forward pass for prediction
    with torch.no_grad():
        logits_b = stage_b_model(tensor)
        probs_b = F.softmax(logits_b, dim=-1).squeeze(0).cpu().numpy()

    if not np.isfinite(probs_b).all():
        raise ValueError("Stage B returned non-finite probabilities")
    grade_idx = int(np.argmax(probs_b))
    pred_grade = STAGE_B_CLASSES[grade_idx]
    confidence_b = float(probs_b[grade_idx])

    prob_dict_b = {STAGE_B_CLASSES[i]: round(float(probs_b[i]), 4) for i in range(4)}

    # 2. Grad-CAM Generation on the predicted ulcer grade
    cam_gen = GradCAMGenerator(stage_b_model, model_name, device)
    cam_mask = cam_gen.generate(tensor, target_class=grade_idx)
    cam_gen.remove_hooks()

    # 3. Save Grad-CAM visualization images
    gradcam_png_path = os.path.join(target_output_dir, "gradcam.png")
    saved_paths = save_gradcam_overlay_cv2(
        raw_image_path=image_path,
        cam_mask=cam_mask,
        model_name=model_name,
        predicted_grade=pred_grade,
        confidence=confidence_b,
        output_png_path=gradcam_png_path,
    )

    # 4. SHAP Explanation
    shap_paths = {}
    if enable_shap:
        print(f"  [3/3] Generating SHAP Multi-Class Attribution Map ({shap_grid_size}x{shap_grid_size} patches)...", flush=True)
        shap_paths = generate_shap_visualizations(
            model=stage_b_model,
            tensor=tensor,
            image_path=image_path,
            target_output_dir=target_output_dir,
            model_name=model_name,
            grade_idx=grade_idx,
            device=device,
            grid_size=shap_grid_size,
            nsamples=shap_samples,
        )
        report["shap_generated"] = bool(shap_paths)
    else:
        report["shap_generated"] = False

    del stage_b_model
    gc.collect()

    report["stage_b"] = {
        "status": "completed",
        "predicted_grade": pred_grade,
        "confidence": confidence_b,
        "confidence_pct": f"{confidence_b * 100:.2f}%",
        "probabilities": prob_dict_b,
        "pathology": GRADE_CLINICAL_DESCRIPTIONS[pred_grade],
    }
    report["final_diagnosis"] = f"Predicted class: {pred_grade}"
    report["clinical_action"] = RESEARCH_NOTICE
    report["gradcam_generated"] = True
    report["output_files"]["gradcam_png"] = saved_paths["gradcam"]
    report["output_files"]["original_png"] = saved_paths["original"]
    report["output_files"]["heatmap_png"] = saved_paths["heatmap"]
    report["output_files"]["overlay_png"] = saved_paths["overlay"]
    report["output_files"].update(shap_paths)

    # 5. Save JSON file
    json_out_path = os.path.join(target_output_dir, "prediction.json")
    with open(json_out_path, "w") as f:
        json.dump(report, f, indent=2)

    report["output_files"]["prediction_json"] = os.path.abspath(json_out_path).replace("\\", "/")
    return report


# =====================================================================
# Two-Stage Pipeline (Folder / Batch Inference)
# =====================================================================

def run_folder_clinical_inference(
    folder_path: str,
    model_name: str = "efficientnet_b0",
    target_output_dir: str = "wag5/results/batch_run",
    device: Optional[torch.device] = None,
    enable_shap: bool = True,
    shap_samples: int = 35,
    shap_grid_size: int = 14,
) -> List[Dict[str, Any]]:
    """
    Runs two-stage clinical inference on all images in a folder.
    Loads Stage A once for all images, then Stage B once for abnormal cases.
    Saves per-image prediction.json, gradcam.png, and SHAP visualizations in subfolders,
    plus consolidated batch_summary.json and batch_summary.csv.
    """
    os.makedirs(target_output_dir, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if os.path.splitext(f.lower())[1] in valid_exts
    ])

    if not image_files:
        print(f"[ERROR] No supported images found in {folder_path}")
        return []

    print("\n" + "=" * 80)
    print(f"BATCH INFERENCE: Processing {len(image_files)} images from {folder_path}")
    print(f"Target Directory: {target_output_dir}")
    print(f"Model: {model_name.upper()} | Device: {device} | SHAP Enabled: {enable_shap}")
    print("=" * 80 + "\n", flush=True)

    # Step 1: Preload and run Stage A for all images
    stage_a_ckpt = find_stage_a_checkpoint(model_name)
    if not stage_a_ckpt:
        raise FileNotFoundError(f"Stage A checkpoint for {model_name} not found")

    print(f"[1/2] Running STAGE A (Screening) with {model_name.upper()}...", flush=True)
    stage_a_model = load_model(model_name, stage_a_ckpt, num_classes=2, device=device)

    stage_a_results = {}
    loaded_tensors = {}

    for f in image_files:
        img_path = os.path.join(folder_path, f)
        try:
            pil_img = Image.open(img_path).convert("RGB")
            tensor = TRANSFORM(pil_img).unsqueeze(0).to(device)
            loaded_tensors[f] = tensor
            with torch.no_grad():
                logits_a = stage_a_model(tensor)
                probs_a = F.softmax(logits_a, dim=-1).squeeze(0).cpu().numpy()
            if not np.isfinite(probs_a).all():
                raise ValueError("Stage A returned non-finite probabilities")
            prob_norm = float(probs_a[0])
            prob_abnorm = float(probs_a[1])
            is_ab = prob_abnorm >= 0.5
            stage_a_results[f] = {
                "prediction": "Abnormal" if is_ab else "Normal",
                "confidence": prob_abnorm if is_ab else prob_norm,
                "confidence_pct": f"{(prob_abnorm if is_ab else prob_norm)*100:.2f}%",
                "probabilities": {
                    "Normal": round(prob_norm, 4),
                    "Abnormal": round(prob_abnorm, 4)
                },
                "is_abnormal": is_ab
            }
        except Exception as e:
            raise RuntimeError(f"Stage A failed for {f}: {e}") from e

    del stage_a_model
    gc.collect()

    abnormal_files = [f for f in image_files if stage_a_results[f]["is_abnormal"]]
    print(f"  Stage A Screening Result: {len(abnormal_files)} Abnormal (Ulcer), {len(image_files) - len(abnormal_files)} Normal\n", flush=True)

    # Step 2: Run Stage B, Grad-CAM, and SHAP for Abnormal images
    stage_b_results = {}
    if abnormal_files:
        print(f"[2/2] Running STAGE B (Severity Grading), Grad-CAM & SHAP for {len(abnormal_files)} abnormal cases...", flush=True)
        stage_b_ckpt = find_stage_b_checkpoint(model_name)
        if not stage_b_ckpt:
            raise FileNotFoundError(f"Stage B checkpoint for {model_name} not found")
        stage_b_model = load_model(model_name, stage_b_ckpt, num_classes=4, device=device)
        cam_gen = GradCAMGenerator(stage_b_model, model_name, device)

        for idx, f in enumerate(abnormal_files, 1):
            tensor = loaded_tensors[f]
            img_path = os.path.join(folder_path, f)
            with torch.no_grad():
                logits_b = stage_b_model(tensor)
                probs_b = F.softmax(logits_b, dim=-1).squeeze(0).cpu().numpy()
            if not np.isfinite(probs_b).all():
                raise ValueError("Stage B returned non-finite probabilities")
            grade_idx = int(np.argmax(probs_b))
            pred_grade = STAGE_B_CLASSES[grade_idx]
            conf_b = float(probs_b[grade_idx])

            cam_mask = cam_gen.generate(tensor, target_class=grade_idx)

            # Subfolder for this image
            stem = os.path.splitext(f)[0]
            img_out_dir = os.path.join(target_output_dir, stem)
            os.makedirs(img_out_dir, exist_ok=True)
            cam_path = os.path.join(img_out_dir, "gradcam.png")

            saved_paths = save_gradcam_overlay_cv2(
                raw_image_path=img_path,
                cam_mask=cam_mask,
                model_name=model_name,
                predicted_grade=pred_grade,
                confidence=conf_b,
                output_png_path=cam_path
            )

            # SHAP generation
            shap_paths = {}
            if enable_shap:
                shap_paths = generate_shap_visualizations(
                    model=stage_b_model,
                    tensor=tensor,
                    image_path=img_path,
                    target_output_dir=img_out_dir,
                    model_name=model_name,
                    grade_idx=grade_idx,
                    device=device,
                    grid_size=shap_grid_size,
                    nsamples=shap_samples,
                )

            stage_b_results[f] = {
                "status": "completed",
                "predicted_grade": pred_grade,
                "confidence": conf_b,
                "confidence_pct": f"{conf_b * 100:.2f}%",
                "probabilities": {STAGE_B_CLASSES[i]: round(float(probs_b[i]), 4) for i in range(4)},
                "pathology": GRADE_CLINICAL_DESCRIPTIONS[pred_grade],
                "gradcam_path": saved_paths["gradcam"],
                "original_path": saved_paths["original"],
                "heatmap_path": saved_paths["heatmap"],
                "overlay_path": saved_paths["overlay"],
                "shap_paths": shap_paths,
            }
            shap_tag = " + SHAP" if shap_paths else ""
            print(f"  [{idx}/{len(abnormal_files)}] {f} -> {pred_grade} ({conf_b*100:.1f}%) | Grad-CAM{shap_tag} saved", flush=True)

        cam_gen.remove_hooks()
        del stage_b_model
        gc.collect()

    # Step 3: Write individual prediction.json and compile summary
    all_reports = []
    summary_rows = []

    for f in image_files:
        stem = os.path.splitext(f)[0]
        img_out_dir = os.path.join(target_output_dir, stem)
        os.makedirs(img_out_dir, exist_ok=True)
        img_path = os.path.join(folder_path, f)

        stg_a = stage_a_results[f]
        is_ab = stg_a["is_abnormal"]

        rep = {
            "image_file": f,
            "image_path": os.path.abspath(img_path).replace("\\", "/"),
            "model": model_name,
            "stage_a": {
                "prediction": stg_a.get("prediction", "Unknown"),
                "confidence": stg_a.get("confidence", 0.0),
                "confidence_pct": stg_a.get("confidence_pct", "0%"),
                "probabilities": stg_a.get("probabilities", {}),
            },
            "output_files": {}
        }

        if is_ab:
            stg_b = stage_b_results[f]
            rep["stage_b"] = {
                "status": "completed",
                "predicted_grade": stg_b["predicted_grade"],
                "confidence": stg_b["confidence"],
                "confidence_pct": stg_b["confidence_pct"],
                "probabilities": stg_b["probabilities"],
                "pathology": stg_b["pathology"]
            }
            rep["final_diagnosis"] = f"Predicted class: {stg_b['predicted_grade']}"
            rep["clinical_action"] = RESEARCH_NOTICE
            rep["gradcam_generated"] = True
            rep["output_files"]["gradcam_png"] = stg_b["gradcam_path"]
            rep["output_files"]["original_png"] = stg_b["original_path"]
            rep["output_files"]["heatmap_png"] = stg_b["heatmap_path"]
            rep["output_files"]["overlay_png"] = stg_b["overlay_path"]
            if stg_b.get("shap_paths"):
                rep["shap_generated"] = True
                rep["output_files"].update(stg_b["shap_paths"])
            else:
                rep["shap_generated"] = False
        else:
            rep["stage_b"] = {
                "status": "skipped",
                "reason": "Stage A predicted the Normal class. The pipeline skipped grading."
            }
            rep["final_diagnosis"] = "Predicted class: Normal"
            rep["clinical_action"] = RESEARCH_NOTICE
            rep["gradcam_generated"] = False
            rep["shap_generated"] = False

        json_path = os.path.join(img_out_dir, "prediction.json")
        with open(json_path, "w") as jf:
            json.dump(rep, jf, indent=2)
        rep["output_files"]["prediction_json"] = os.path.abspath(json_path).replace("\\", "/")

        all_reports.append(rep)
        summary_rows.append({
            "image_file": f,
            "stage_a": rep["stage_a"]["prediction"],
            "stage_a_conf": rep["stage_a"]["confidence_pct"],
            "stage_b_grade": rep["stage_b"].get("predicted_grade", "N/A"),
            "stage_b_conf": rep["stage_b"].get("confidence_pct", "N/A"),
            "diagnosis": rep["final_diagnosis"],
            "gradcam": rep["output_files"].get("gradcam_png", "N/A"),
            "shap_multiclass": rep["output_files"].get("shap_multiclass", "N/A"),
            "prediction_json": rep["output_files"]["prediction_json"],
        })

    # Save batch summary files
    summary_json_path = os.path.join(target_output_dir, "batch_summary.json")
    with open(summary_json_path, "w") as sf:
        json.dump(all_reports, sf, indent=2)

    df_summary = pd.DataFrame(summary_rows)
    summary_csv_path = os.path.join(target_output_dir, "batch_summary.csv")
    df_summary.to_csv(summary_csv_path, index=False)

    print("\n" + "=" * 80)
    print(f"BATCH INFERENCE COMPLETED ({len(all_reports)} images processed)")
    print(f"  - Consolidated JSON: {summary_json_path}")
    print(f"  - Consolidated CSV:  {summary_csv_path}")
    print(f"  - Individual Subfolders: {target_output_dir}/<image_name>/")
    print("=" * 80 + "\n", flush=True)

    return all_reports


# =====================================================================
# CLI Driver
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="wag5 Two-Stage Research Inference with Grad-CAM and SHAP")
    parser.add_argument("--image", type=str, default=None, help="Input image path OR directory containing images")
    parser.add_argument("--folder", type=str, default=None, help="Folder containing images for batch inference")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                        help="Model: efficientnet_b0, mobilenetv3_small, resnet50, vit_tiny, dfu_mambakan")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder name or path")
    parser.add_argument("folder_name", nargs="?", default=None, help="Optional output folder name passed at the end")
    parser.add_argument("--device", type=str, default=None, help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--no_shap", action="store_true", help="Skip SHAP attribution maps to accelerate inference")
    parser.add_argument("--shap_samples", type=int, default=35, help="Number of samples for SHAP GradientExplainer (default: 35)")
    parser.add_argument("--shap_grid", type=int, default=14, help="Block patch grid size (default: 14 for 14x14 patches)")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    input_target = args.folder or args.image or "test_images/0001.jpeg"

    # Check relative to PROJECT_ROOT if not directly found
    if not os.path.exists(input_target):
        alt = os.path.join(PROJECT_ROOT, input_target)
        if os.path.exists(alt):
            input_target = alt

    # Resolve target directory name
    dir_name = args.folder_name or args.out_dir
    if not dir_name:
        base = os.path.splitext(os.path.basename(os.path.normpath(input_target)))[0]
        dir_name = f"results/infer_{base}_{args.model}"

    target_dir = os.path.abspath(dir_name)

    print("\n" + "=" * 80)
    print(f"wag5 TWO-STAGE RESEARCH INFERENCE & EXPLAINABILITY (Device: {device})")
    print("=" * 80)
    print(f"Input Path:    {input_target}")
    print(f"Model:         {args.model.upper()}")
    print(f"Output Folder: {target_dir}")
    print(f"SHAP Enabled:  {not args.no_shap} (Samples: {args.shap_samples}, Grid: {args.shap_grid}x{args.shap_grid})")
    print("-" * 80, flush=True)

    if not os.path.exists(input_target):
        print(f"[ERROR] Path not found: {input_target}")
        return

    # Check if input is a directory (Folder / Batch mode)
    if os.path.isdir(input_target):
        run_folder_clinical_inference(
            folder_path=input_target,
            model_name=args.model,
            target_output_dir=target_dir,
            device=device,
            enable_shap=not args.no_shap,
            shap_samples=args.shap_samples,
            shap_grid_size=args.shap_grid,
        )
        return

    # Single Image Mode
    report = run_two_stage_clinical_inference(
        image_path=input_target,
        model_name=args.model,
        target_output_dir=target_dir,
        device=device,
        enable_shap=not args.no_shap,
        shap_samples=args.shap_samples,
        shap_grid_size=args.shap_grid,
    )

    # CLI Output
    stg_a = report["stage_a"]
    print(f"\n[STAGE A: SCREENING] -> {stg_a['prediction']} ({stg_a['confidence_pct']})")
    print(f"  - Normal:   {stg_a['probabilities']['Normal']*100:.2f}%")
    print(f"  - Abnormal: {stg_a['probabilities']['Abnormal']*100:.2f}%")

    stg_b = report["stage_b"]
    if stg_b.get("status") == "completed":
        print(f"\n[STAGE B: SEVERITY GRADING] -> {stg_b['predicted_grade']} ({stg_b['confidence_pct']})")
        probs = stg_b["probabilities"]
        print(f"  - Grade 1: {probs['Grade 1']*100:.2f}% | Grade 2: {probs['Grade 2']*100:.2f}% | Grade 3: {probs['Grade 3']*100:.2f}% | Grade 4: {probs['Grade 4']*100:.2f}%")
        print(f"  - Class description: {stg_b['pathology']}")
        print(f"\n[EXPLAINABILITY GENERATED]")
        print(f"  - Grad-CAM: Model attribution heatmap rendered")
        if report.get("shap_generated"):
            print(f"  - SHAP:     Multi-class feature attribution map generated ({args.shap_grid}x{args.shap_grid} patches)")
    else:
        print(f"\n[STAGE B: SEVERITY GRADING] -> SKIPPED ({stg_b.get('reason', '')})")
        print(f"[EXPLAINABILITY OMITTED]   -> Stage A predicted Normal. Grading was skipped.")

    print("-" * 80)
    print(f"MODEL OUTPUT: {report['final_diagnosis']}")
    print(f"{report['clinical_action']}")
    print("-" * 80)
    print(f"SAVED FILES IN: {target_dir}")
    for k, p in report["output_files"].items():
        print(f"  [OK] {k}: {p}")
    print("=" * 80 + "\n", flush=True)


if __name__ == "__main__":
    main()
