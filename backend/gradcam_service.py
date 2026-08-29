"""
gradcam_service.py - Grad-CAM service for DhrustiX backend.
Reuses the verified M3 gradcam_module.py implementation.
Target layer: model.features[-1][0]  (Conv2d 320->1280)
"""

import os
import sys
import uuid
import time
import numpy as np
import cv2
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gradcam_module import GradCAM, cam_to_heatmap, overlay_heatmap

OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def generate_gradcam(
    model,
    tensor: torch.Tensor,
    logits: torch.Tensor,
    img_np: np.ndarray,
    pred_class: int,
) -> dict:
    """
    Generate Grad-CAM heatmap and overlay for the predicted class.

    Returns dict with:
        heatmap_filename, overlay_filename,
        heatmap_path, overlay_path,
        cam_max, cam_nonzero_pct, time_s
    """
    t0 = time.time()
    H, W = img_np.shape[:2]

    # Attach hooks to the existing model
    gradcam = GradCAM(model)

    try:
        # Re-run forward+backward using the same model
        model.zero_grad()
        with torch.enable_grad():
            # Re-run forward (logits from predict() already computed but we need
            # a fresh graph for backward)
            logits_fresh = model(tensor)
            score = logits_fresh[0, pred_class]
            score.backward()

        assert gradcam._activations is not None, "Activations not captured"
        assert gradcam._gradients is not None, "Gradients not captured"

        weights = gradcam._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * gradcam._activations).sum(dim=1).squeeze()
        cam = torch.relu(cam)
        cam_np = cam.detach().cpu().numpy()

        assert not np.isnan(cam_np).any(), "NaN in CAM"
        assert not np.isinf(cam_np).any(), "Inf in CAM"

        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

    finally:
        gradcam.remove_hooks()

    # Generate heatmap and overlay
    heatmap_bgr = cam_to_heatmap(cam_np, (H, W))
    overlay_rgb = overlay_heatmap(heatmap_bgr, img_np)

    # Save with unique filenames
    uid = uuid.uuid4().hex[:12]
    heatmap_filename = f"heatmap_{uid}.png"
    overlay_filename = f"overlay_{uid}.png"
    heatmap_path = os.path.join(OUTPUTS_DIR, heatmap_filename)
    overlay_path  = os.path.join(OUTPUTS_DIR, overlay_filename)

    cv2.imwrite(heatmap_path, heatmap_bgr)
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    elapsed = time.time() - t0

    return {
        "heatmap_filename": heatmap_filename,
        "overlay_filename":  overlay_filename,
        "heatmap_path":      heatmap_path,
        "overlay_path":      overlay_path,
        "cam_max":           round(float(cam_np.max()), 4),
        "cam_nonzero_pct":   round(float((cam_np > 0.01).mean() * 100), 2),
        "time_s":            round(elapsed, 3),
    }
