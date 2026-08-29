"""
verify_m3.py - DhrustiX M3 Automated Verification Script

Runs all M3 acceptance criteria and writes verification_report.txt.
Reports PASS / FAIL for every check.
"""

import os
import sys
import time
import hashlib
import numpy as np
import torch
import torch.nn as nn
import cv2
from PIL import Image

# Paths
BASE_DIR     = r"C:\Users\TRISHUL\Desktop\DhrustiX"
CHECKPOINT   = os.path.join(BASE_DIR, "models", "efficientnet_b0_best.pth")
METADATA_CSV = os.path.join(BASE_DIR, "APTOS_CLEANED", "cleaned_metadata.csv")
IMAGES_DIR   = os.path.join(BASE_DIR, "APTOS_CLEANED", "images")
RESULTS_DIR  = os.path.join(BASE_DIR, "M3_RESULTS")
REPORT_PATH  = os.path.join(RESULTS_DIR, "verification_report.txt")

EXPECTED_SHA256 = "f087183322ff22d0eb7f4aa6e818159d84c98e4997af5c725101fae11f689798"

EXTERNAL_VAL_MARKERS = [
    os.path.join(BASE_DIR, "external_val"),
    os.path.join(BASE_DIR, "external_validation"),
    os.path.join(BASE_DIR, "test_external"),
]

# Helpers
checks = []

def check(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    checks.append((name, status, detail))
    tag = "[+]" if passed else "[-]"
    msg = f"  [{status}] {tag} {name}"
    if detail:
        msg += f"  -- {detail}"
    print(msg)
    return passed

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

sys.path.insert(0, BASE_DIR)
from gradcam_module import (
    build_model, GradCAM, load_image, preprocess,
    cam_to_heatmap, overlay_heatmap, CLASS_NAMES
)

print("\n" + "=" * 65)
print("  DhrustiX M3 -- Automated Verification")
print("=" * 65 + "\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# =============================================================================
# SECTION 1 - M2 Checkpoint Integrity
# =============================================================================
print("--- Section 1: M2 Checkpoint Integrity ---")

ckpt_exists = os.path.isfile(CHECKPOINT)
check("M2 checkpoint file exists", ckpt_exists, CHECKPOINT)

if ckpt_exists:
    actual_sha = sha256_file(CHECKPOINT)
    sha_match  = actual_sha == EXPECTED_SHA256
    check("M2 checkpoint SHA-256 matches", sha_match,
          f"expected={EXPECTED_SHA256[:16]}...  actual={actual_sha[:16]}...")
else:
    check("M2 checkpoint SHA-256 matches", False, "File missing")

# =============================================================================
# SECTION 2 - Model Loading & Architecture
# =============================================================================
print("\n--- Section 2: Model Loading & Architecture ---")

model = None
try:
    model = build_model(CHECKPOINT, device)
    check("Checkpoint loads without error", True)
except Exception as e:
    check("Checkpoint loads without error", False, str(e))

if model is not None:
    check("Model is in eval mode", not model.training)

    has_features   = hasattr(model, "features")
    has_classifier = hasattr(model, "classifier")
    check("Model has 'features' attribute",   has_features)
    check("Model has 'classifier' attribute", has_classifier)

    if has_classifier:
        final_linear = None
        for m in model.classifier.modules():
            if isinstance(m, nn.Linear):
                final_linear = m
        if final_linear is not None:
            check("Classifier outputs 5 classes",
                  final_linear.out_features == 5,
                  f"out_features={final_linear.out_features}")
        else:
            check("Classifier outputs 5 classes", False, "No Linear found")

    if has_features:
        target_layer = model.features[-1][0]
        is_conv = isinstance(target_layer, nn.Conv2d)
        check("Target Grad-CAM layer is Conv2d", is_conv,
              f"type={type(target_layer).__name__}")
        if is_conv:
            check("Target layer in_channels=320",
                  target_layer.in_channels == 320,
                  f"in_channels={target_layer.in_channels}")
            check("Target layer out_channels=1280",
                  target_layer.out_channels == 1280,
                  f"out_channels={target_layer.out_channels}")

# =============================================================================
# SECTION 3 - Inference & Probabilities
# =============================================================================
print("\n--- Section 3: Inference & Probabilities ---")

import pandas as pd
meta = pd.read_csv(METADATA_CSV)
test_images = []
for cls in range(5):
    row = meta[meta["diagnosis"] == cls].iloc[0]
    test_images.append((row["id_code"], int(row["diagnosis"])))

gradcam = GradCAM(model)

inference_ok = True
prob_sum_ok  = True
conf_range   = True
five_probs   = True
probs        = None
confidence   = None

for img_id, true_cls in test_images:
    img_path = os.path.join(IMAGES_DIR, f"{img_id}.png")
    try:
        img_pil, img_np = load_image(img_path)
        tensor = preprocess(img_pil, device)
        cam_np, pred_cls, confidence, probs = gradcam.generate(tensor)
        if not (abs(probs.sum() - 1.0) < 1e-4):
            prob_sum_ok = False
        if not (0.0 <= confidence <= 1.0):
            conf_range = False
        if len(probs) != 5:
            five_probs = False
    except Exception as e:
        inference_ok = False
        print(f"    Inference error on {img_id}: {e}")

check("Inference runs on all 5 DR classes", inference_ok)
check("5 probabilities produced", five_probs,
      f"len={len(probs) if probs is not None else 'N/A'}")
check("Probabilities sum ~1.0", prob_sum_ok,
      f"sum={probs.sum():.6f}" if probs is not None else "N/A")
check("Confidence in [0, 1]", conf_range,
      f"conf={confidence:.4f}" if confidence is not None else "N/A")

# =============================================================================
# SECTION 4 - Grad-CAM Hooks & Activations
# =============================================================================
print("\n--- Section 4: Grad-CAM Hooks & Activations ---")

check("Activations captured (non-None)", gradcam._activations is not None)
check("Gradients captured (non-None)",   gradcam._gradients  is not None)

if gradcam._activations is not None:
    act_shape = gradcam._activations.shape
    check("Activations shape (1, 1280, H, W)",
          len(act_shape) == 4 and act_shape[1] == 1280,
          f"shape={tuple(act_shape)}")
    check("Activations are finite",
          bool(torch.isfinite(gradcam._activations).all()))

if gradcam._gradients is not None:
    grad_nonzero = bool((gradcam._gradients.abs() > 1e-10).any())
    check("Gradients are non-zero", grad_nonzero,
          f"max_abs={gradcam._gradients.abs().max().item():.6f}")
    check("Gradients are finite",
          bool(torch.isfinite(gradcam._gradients).all()))

# =============================================================================
# SECTION 5 - Heatmap Quality
# =============================================================================
print("\n--- Section 5: Heatmap Quality ---")

img_pil_v, img_np_v = load_image(os.path.join(IMAGES_DIR, f"{test_images[4][0]}.png"))
H_v, W_v = img_np_v.shape[:2]
tensor_v  = preprocess(img_pil_v, device)
cam_v, pred_v, conf_v, probs_v = gradcam.generate(tensor_v)

check("Heatmap is not blank (max > 0)",
      float(cam_v.max()) > 1e-6,
      f"max={cam_v.max():.4f}")
check("Heatmap has no NaN values",
      not np.isnan(cam_v).any())
check("Heatmap has no Inf values",
      not np.isinf(cam_v).any())
check("Heatmap values in [0, 1]",
      float(cam_v.min()) >= 0.0 and float(cam_v.max()) <= 1.0,
      f"min={cam_v.min():.4f}  max={cam_v.max():.4f}")
check("Heatmap is not constant (std > 0)",
      float(np.std(cam_v)) > 1e-6,
      f"std={np.std(cam_v):.4f}")
check("Heatmap has >5% nonzero pixels",
      float((cam_v > 0.01).mean()) > 0.05,
      f"nonzero={float((cam_v > 0.01).mean())*100:.1f}%")

heatmap_bgr = cam_to_heatmap(cam_v, (H_v, W_v))
overlay_rgb = overlay_heatmap(heatmap_bgr, img_np_v)

check("Heatmap dimensions match image",
      heatmap_bgr.shape[:2] == (H_v, W_v),
      f"heatmap={heatmap_bgr.shape[:2]}  image=({H_v},{W_v})")
check("Overlay dimensions match image",
      overlay_rgb.shape[:2] == (H_v, W_v),
      f"overlay={overlay_rgb.shape[:2]}  image=({H_v},{W_v})")
check("Original image unchanged after Grad-CAM",
      np.array_equal(img_np_v, np.array(img_pil_v)))

# =============================================================================
# SECTION 6 - Target-Class Sanity Check
# =============================================================================
print("\n--- Section 6: Target-Class Sanity Check ---")

cams_tc = {}
for tc in range(5):
    cam_tc, _, _, _ = gradcam.generate(tensor_v, target_class=tc)
    cams_tc[tc] = cam_tc

diffs  = [float(np.mean(np.abs(cams_tc[i] - cams_tc[0]))) for i in range(1, 5)]
varies = any(d > 1e-4 for d in diffs)
check("Heatmap changes with different target class", varies,
      f"mean diffs vs cls0: {[round(d,4) for d in diffs]}")

gradcam.remove_hooks()

# =============================================================================
# SECTION 7 - Output Files
# =============================================================================
print("\n--- Section 7: Output Files ---")

check("M3_RESULTS/ directory exists",       os.path.isdir(RESULTS_DIR))
check("M3_RESULTS/original/ exists",        os.path.isdir(os.path.join(RESULTS_DIR, "original")))
check("M3_RESULTS/heatmaps/ exists",        os.path.isdir(os.path.join(RESULTS_DIR, "heatmaps")))
check("M3_RESULTS/overlays/ exists",        os.path.isdir(os.path.join(RESULTS_DIR, "overlays")))
check("M3_RESULTS/comparisons/ exists",     os.path.isdir(os.path.join(RESULTS_DIR, "comparisons")))

pred_csv = os.path.join(RESULTS_DIR, "predictions.csv")
check("predictions.csv exists", os.path.isfile(pred_csv))
if os.path.isfile(pred_csv):
    df_pred = pd.read_csv(pred_csv)
    required_cols = [
        "image", "predicted_class", "predicted_label",
        "confidence", "prob_no_dr", "prob_mild",
        "prob_moderate", "prob_severe", "prob_proliferative",
        "heatmap_path", "overlay_path"
    ]
    missing = [c for c in required_cols if c not in df_pred.columns]
    check("predictions.csv has required columns",
          len(missing) == 0,
          f"missing={missing}" if missing else f"{len(df_pred)} rows, all columns present")

check("gradcam_summary.txt exists",
      os.path.isfile(os.path.join(RESULTS_DIR, "gradcam_summary.txt")))

orig_files = os.listdir(os.path.join(RESULTS_DIR, "original"))
heat_files = os.listdir(os.path.join(RESULTS_DIR, "heatmaps"))
over_files  = os.listdir(os.path.join(RESULTS_DIR, "overlays"))
comp_files  = os.listdir(os.path.join(RESULTS_DIR, "comparisons"))
check("original/ has image files",    len(orig_files) > 0, f"{len(orig_files)} files")
check("heatmaps/ has image files",    len(heat_files) > 0, f"{len(heat_files)} files")
check("overlays/ has image files",    len(over_files) > 0, f"{len(over_files)} files")
check("comparisons/ has image files", len(comp_files) > 0, f"{len(comp_files)} files")

# =============================================================================
# SECTION 8 - Dataset Protection
# =============================================================================
print("\n--- Section 8: Dataset Protection ---")

check("APTOS_CLEANED metadata exists", os.path.isfile(METADATA_CSV))
aptos_img_count = len(os.listdir(IMAGES_DIR)) if os.path.isdir(IMAGES_DIR) else 0
check("APTOS_CLEANED images exist",
      aptos_img_count > 0, f"{aptos_img_count} images")

ext_used = any(os.path.isdir(p) for p in EXTERNAL_VAL_MARKERS)
check("External validation dataset NOT used", not ext_used,
      "No external_val directory found" if not ext_used else "WARNING: external dir found")

# =============================================================================
# SECTION 9 - Demo Script
# =============================================================================
print("\n--- Section 9: Demo Script ---")

demo_path = os.path.join(BASE_DIR, "gradcam_demo.py")
check("gradcam_demo.py exists", os.path.isfile(demo_path))
if os.path.isfile(demo_path):
    with open(demo_path) as f:
        demo_src = f.read()
    check("Demo uses --image argument", "--image" in demo_src)
    check("Demo has CUDA + CPU fallback",
          "cuda" in demo_src and "cpu" in demo_src)

# =============================================================================
# SUMMARY
# =============================================================================
n_pass = sum(1 for _, s, _ in checks if s == "PASS")
n_fail = sum(1 for _, s, _ in checks if s == "FAIL")
total  = len(checks)

print("\n" + "=" * 65)
print(f"  VERIFICATION SUMMARY: {n_pass}/{total} PASS  |  {n_fail} FAIL")
print("=" * 65)

# Write verification_report.txt
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("=" * 65 + "\n")
    f.write("  DhrustiX -- M3 VERIFICATION REPORT\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"Date/Time : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Device    : {device}\n")
    f.write(f"Checkpoint: {CHECKPOINT}\n\n")

    for name, status, detail in checks:
        line = f"  [{status}] {name}"
        if detail:
            line += f"\n         -> {detail}"
        f.write(line + "\n")

    f.write("\n" + "=" * 65 + "\n")
    f.write(f"  TOTAL: {n_pass}/{total} PASS  |  {n_fail} FAIL\n")
    f.write("=" * 65 + "\n\n")

    if n_fail == 0:
        f.write("VERDICT: M3 COMPLETE -- All acceptance criteria PASSED.\n")
    else:
        f.write(f"VERDICT: {n_fail} check(s) FAILED -- review above.\n")

    f.write("\nINTERPRETATION NOTE:\n")
    f.write("  Grad-CAM highlights regions that contributed most strongly\n")
    f.write("  to the model's prediction. This is an explainability\n")
    f.write("  visualization, not a clinical diagnostic tool.\n")

print(f"\nSaved: {REPORT_PATH}")

if n_fail == 0:
    print("\n  [COMPLETE] M3 COMPLETE -- All checks passed.")
else:
    print(f"\n  [FAIL] {n_fail} check(s) failed.")
    sys.exit(1)
