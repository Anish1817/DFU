"""
High-Resolution Explainability & Grad-CAM Visualization Module for wag5.
Ultra-lightweight, zero-matplotlib memory overhead.

Supports:
1. DFU-MambaKAN (Token Grad-CAM: Equations 11-12 on 14x14 token grid)
2. EfficientNet-B0 (Final semantic convolutional feature map: features[-1])
3. MobileNetV3-Small (Final convolutional feature map: features[-1])
4. ResNet50 (Final residual stage bottleneck: layer4[-1])
5. ViT-Tiny (Final patch token gradient-activation attribution)

Produces clean 3-panel clinical visualizations:
[ Input Image ] | [ High-Res Saliency Heatmap ] | [ Lesion-Focused Clinical Overlay ]
"""

import os
import sys

# Prevent OpenBLAS / MKL / OMP memory allocation failure on low RAM
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import glob
import math
import gc
import argparse
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from wag5.infer import (
    build_model_architecture,
    load_model,
    find_stage_a_checkpoint,
    find_stage_b_checkpoint,
    TRANSFORM,
    STAGE_A_CLASSES,
    STAGE_B_CLASSES,
    GRADE_CLINICAL_DESCRIPTIONS,
    DFUMambaKAN,
)


class GradCAMGenerator:
    """
    Architecture-aware Grad-CAM engine for CNN, ViT, and Mamba-KAN models.
    """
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
            target_layer = self.model.blocks[0].dw.dw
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

    def generate(self, image_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
        self.model.eval()
        self.activations.clear()
        self.gradients.clear()

        image_tensor = image_tensor.clone().detach().to(self.device)
        image_tensor.requires_grad = True

        # --- 1. DFU-MambaKAN: CNN Grad-CAM on Block[0] depthwise Conv2d ---
        if self.model_name == "dfu_mambakan":
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(logits.argmax(dim=-1).item())
            target_idx = pred_idx if target_class is None else target_class
            confidence = float(probs[target_idx].item())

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

        # --- 2. ViT-Tiny: Attention Rollout ---
        elif "vit_tiny" in self.model_name:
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
                    attn_mean = attn.mean(dim=1).squeeze(0)
                    attn_aug = 0.5 * attn_mean + 0.5 * torch.eye(attn_mean.shape[-1], device=self.device)
                    result = attn_aug @ result

                cls_attn = result[0, 1:]  # [196]
                cam = cls_attn.view(1, 1, 14, 14)
                cam = F.interpolate(cam, size=(224, 224), mode="bicubic", align_corners=False)
                cam = cam.squeeze().cpu().numpy()

            # Get prediction info
            with torch.no_grad():
                logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(logits.argmax(dim=-1).item())
            target_idx = pred_idx if target_class is None else target_class
            confidence = float(probs[target_idx].item())

        # --- 3. CNN Baselines (EfficientNet-B0, MobileNetV3-Small, ResNet50) ---
        else:
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(logits.argmax(dim=-1).item())
            target_idx = pred_idx if target_class is None else target_class
            confidence = float(probs[target_idx].item())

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

        # Min-max normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam, pred_idx, confidence

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


# =====================================================================
# Pure OpenCV Visualization Renderer (Zero Matplotlib Memory)
# =====================================================================

def render_gradcam_figure_cv2(
    raw_image_path: str,
    cam_mask: np.ndarray,
    model_name: str,
    stage_name: str,
    predicted_label: str,
    confidence: float,
    output_path: str,
) -> str:
    # 1. Load and resize original image
    raw_bgr = cv2.imread(raw_image_path)
    if raw_bgr is None:
        raw_pil = Image.open(raw_image_path).convert("RGB")
        raw_bgr = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)
    raw_bgr = cv2.resize(raw_bgr, (256, 256))

    # 2. Smooth CAM mask & create heatmap
    cam_smooth = cv2.GaussianBlur(cam_mask, (7, 7), sigmaX=1.5, sigmaY=1.5)
    cam_smooth = np.clip(cam_smooth, 0.0, 1.0)
    cam_resized = cv2.resize(cam_smooth, (256, 256))

    heatmap_u8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    # 3. Blend overlay
    overlay_bgr = cv2.addWeighted(raw_bgr, 0.6, heatmap_bgr, 0.4, 0)

    # 4. Add panel labels
    def add_panel_label(img, text, subtext=""):
        res = img.copy()
        cv2.rectangle(res, (0, 0), (256, 36), (20, 20, 20), -1)
        cv2.putText(res, text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if subtext:
            cv2.putText(res, subtext, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 200), 1, cv2.LINE_AA)
        return res

    panel1 = add_panel_label(raw_bgr, "Original Image", os.path.basename(raw_image_path)[:22])
    panel2 = add_panel_label(heatmap_bgr, "Grad-CAM Saliency", model_name.upper())
    panel3 = add_panel_label(overlay_bgr, "Clinical Overlay", f"{predicted_label} ({confidence*100:.1f}%)")

    # Stack horizontally (256 x 768)
    panels_combined = np.hstack([panel1, panel2, panel3])

    # Top banner header (60 x 768)
    header = np.ones((60, 768, 3), dtype=np.uint8) * 28
    cv2.putText(header, f"EXPLAINABLE AI (XAI) ATTRIBUTION -- {model_name.upper()}",
                (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, f"Task: {stage_name} | Predicted: {predicted_label} | Confidence: {confidence*100:.2f}%",
                (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA)

    final_canvas = np.vstack([header, panels_combined])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, final_canvas)
    return output_path


def run_gradcam_inference(
    image_path: str,
    model_name: str = "efficientnet_b0",
    stage: str = "b",
    device: Optional[torch.device] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    gc.collect()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")

    stage = stage.lower()
    num_classes = 2 if stage == "a" else 4
    class_names = STAGE_A_CLASSES if stage == "a" else STAGE_B_CLASSES
    stage_title = "Stage A (Screening)" if stage == "a" else "Stage B (Severity Grading)"

    if stage == "a":
        ckpt = find_stage_a_checkpoint(model_name)
    else:
        ckpt = find_stage_b_checkpoint(model_name)

    if not ckpt or not os.path.exists(ckpt):
        raise FileNotFoundError(f"Could not locate Stage {stage.upper()} checkpoint for {model_name}!")

    model = load_model(model_name, ckpt, num_classes=num_classes, device=device)

    # Preprocess image
    raw_img = Image.open(image_path).convert("RGB")
    tensor_img = TRANSFORM(raw_img).unsqueeze(0).to(device)

    # Generate Grad-CAM
    cam_gen = GradCAMGenerator(model, model_name, device)
    cam_mask, pred_idx, confidence = cam_gen.generate(tensor_img)
    cam_gen.remove_hooks()

    pred_label = class_names[pred_idx]

    # Save visualization
    fname = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = output_dir or os.path.join(PROJECT_ROOT, "wag5/results/gradcam")
    out_img_path = os.path.join(out_dir, f"{fname}_{model_name}_stage{stage.upper()}_gradcam.png")

    render_gradcam_figure_cv2(
        raw_image_path=image_path,
        cam_mask=cam_mask,
        model_name=model_name,
        stage_name=stage_title,
        predicted_label=pred_label,
        confidence=confidence,
        output_path=out_img_path,
    )

    del model
    del tensor_img
    gc.collect()

    return {
        "image_path": image_path,
        "model_name": model_name,
        "stage": stage.upper(),
        "predicted_label": pred_label,
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.2f}%",
        "gradcam_image_path": out_img_path,
    }


# =====================================================================
# CLI Driver
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="wag5 High-Resolution Grad-CAM Saliency Engine")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                        help="Model: efficientnet_b0, mobilenetv3_small, resnet50, vit_tiny, dfu_mambakan, or 'all'")
    parser.add_argument("--image", type=str, default="test_images/0001.jpeg", help="Input image path")
    parser.add_argument("--stage", type=str, default="b", choices=["a", "b", "both"],
                        help="Stage to visualize: 'a' (Screening), 'b' (Severity Grading), or 'both'")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save Grad-CAM visualizations")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 80)
    print(f"wag5 CLINICAL GRAD-CAM SALIENCY VISUALIZER (Device: {device})")
    print("=" * 80)

    stages_to_run = ["a", "b"] if args.stage == "both" else [args.stage]
    models_to_run = ["efficientnet_b0", "mobilenetv3_small", "resnet50", "vit_tiny", "dfu_mambakan"] if args.model.lower() == "all" else [args.model]

    for m_name in models_to_run:
        for stg in stages_to_run:
            print(f"\n[Generating Grad-CAM] Model: {m_name.upper()} | Stage: {stg.upper()} | Image: {args.image}")
            try:
                res = run_gradcam_inference(
                    image_path=args.image,
                    model_name=m_name,
                    stage=stg,
                    device=device,
                    output_dir=args.output_dir,
                )
                print(f"  [OK] Prediction: {res['predicted_label']} ({res['confidence_pct']})")
                print(f"  [OK] Saliency Map Saved: {res['gradcam_image_path']}")
            except Exception as e:
                print(f"  [ERROR] {e}")

    print("\n" + "=" * 80)
    print("Grad-CAM generation complete! Visualizations stored in wag5/results/gradcam/")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
