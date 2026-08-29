"""
gradcam_demo.py — DhrustiX M3 Grad-CAM Demo

Usage:
    python gradcam_demo.py --image "path/to/retinal_image.png"
    python gradcam_demo.py --image "path/to/image.png" --target_class 4
    python gradcam_demo.py --image "path/to/image.png" --save_dir "my_output/"

Produces:
    - Predicted DR class + confidence
    - All 5 class probabilities
    - Saved: original, heatmap, overlay
    - CUDA if available, CPU fallback
"""

import argparse
import os
import sys
import time
import numpy as np
import cv2
import torch

from gradcam_module import (
    build_model, GradCAM, load_image, preprocess,
    cam_to_heatmap, overlay_heatmap, CLASS_NAMES
)

CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "efficientnet_b0_best.pth")


def run_demo(image_path: str, target_class: int = None, save_dir: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(CHECKPOINT):
        print(f"ERROR: Checkpoint not found: {CHECKPOINT}")
        sys.exit(1)

    # ── Load model ─────────────────────────────────────────────────────────────
    t0 = time.time()
    model = build_model(CHECKPOINT, device)
    gradcam = GradCAM(model)
    load_time = time.time() - t0

    # ── Load & preprocess image ────────────────────────────────────────────────
    img_pil, img_np = load_image(image_path)
    H, W = img_np.shape[:2]
    tensor = preprocess(img_pil, device)

    # ── Run Grad-CAM ───────────────────────────────────────────────────────────
    t1 = time.time()
    cam_np, pred_cls, confidence, probs = gradcam.generate(tensor, target_class=target_class)
    gradcam.remove_hooks()
    gradcam_time = time.time() - t1

    # ── Generate heatmap & overlay ─────────────────────────────────────────────
    heatmap_bgr = cam_to_heatmap(cam_np, (H, W))
    overlay_rgb = overlay_heatmap(heatmap_bgr, img_np)

    # ── Save outputs ───────────────────────────────────────────────────────────
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "M3_RESULTS")
    os.makedirs(save_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    orig_path = os.path.join(save_dir, f"{stem}_original.png")
    heat_path = os.path.join(save_dir, f"{stem}_heatmap.png")
    over_path = os.path.join(save_dir, f"{stem}_overlay.png")

    cv2.imwrite(orig_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    cv2.imwrite(heat_path, heatmap_bgr)
    cv2.imwrite(over_path, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  DhrustiX — Grad-CAM Explainability Result")
    print("=" * 55)
    print(f"  Image          : {image_path}")
    print(f"  Device         : {device}")
    print(f"  Model load     : {load_time:.2f}s")
    print(f"  Grad-CAM time  : {gradcam_time:.3f}s")
    print("-" * 55)
    print(f"  Predicted Class: {pred_cls}  —  {CLASS_NAMES[pred_cls]}")
    print(f"  Confidence     : {confidence:.4f}")
    if target_class is not None:
        print(f"  Grad-CAM target: class {target_class} ({CLASS_NAMES[target_class]})")
    print("-" * 55)
    print("  All 5 class probabilities:")
    for i in range(5):
        bar = "█" * int(probs[i] * 20)
        print(f"    [{i}] {CLASS_NAMES[i]:18s}: {probs[i]:.4f}  {bar}")
    print(f"  Probabilities sum: {probs.sum():.6f}")
    print("-" * 55)
    print(f"  Heatmap max    : {cam_np.max():.4f}")
    print(f"  Heatmap nonzero: {(cam_np > 0.01).mean() * 100:.1f}%")
    print("-" * 55)
    print(f"  Saved original : {orig_path}")
    print(f"  Saved heatmap  : {heat_path}")
    print(f"  Saved overlay  : {over_path}")
    print("=" * 55)
    print("  NOTE: Grad-CAM highlights regions that contributed most")
    print("  strongly to the model's prediction. This is an")
    print("  explainability visualization, not a clinical tool.")
    print("=" * 55 + "\n")

    return {
        "image": image_path,
        "predicted_class": pred_cls,
        "predicted_label": CLASS_NAMES[pred_cls],
        "confidence": round(float(confidence), 4),
        "prob_no_dr": round(float(probs[0]), 4),
        "prob_mild": round(float(probs[1]), 4),
        "prob_moderate": round(float(probs[2]), 4),
        "prob_severe": round(float(probs[3]), 4),
        "prob_proliferative": round(float(probs[4]), 4),
        "heatmap_path": heat_path,
        "overlay_path": over_path,
        "original_path": orig_path,
        "gradcam_time_s": round(gradcam_time, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DhrustiX Grad-CAM Demo — EfficientNet-B0 DR Classification"
    )
    parser.add_argument("--image", required=True, help="Path to retinal image")
    parser.add_argument("--target_class", type=int, default=None,
                        help="Optional: force Grad-CAM for this class (0-4)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Output directory (default: M3_RESULTS/)")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        print(f"ERROR: Image not found: {args.image}")
        sys.exit(1)

    run_demo(args.image, target_class=args.target_class, save_dir=args.save_dir)
