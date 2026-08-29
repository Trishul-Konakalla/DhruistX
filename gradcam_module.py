"""
gradcam_module.py — Grad-CAM for EfficientNet-B0 (DhrustiX M3)

Target layer: model.features[-1][0]  (final Conv2d, 320->1280, before global avg pool)
"""

import numpy as np
import torch
import torch.nn as nn
import cv2
from torchvision.models import efficientnet_b0
from torchvision import transforms
from PIL import Image

CLASS_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def build_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    model = efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(1280, 5),
    )
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


class GradCAM:
    """Grad-CAM for EfficientNet-B0 targeting model.features[-1][0]."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._activations = None
        self._gradients = None
        self._hook_handles = []
        target_layer = model.features[-1][0]
        self._hook_handles.append(
            target_layer.register_forward_hook(self._save_activations)
        )
        self._hook_handles.append(
            target_layer.register_full_backward_hook(self._save_gradients)
        )

    def _save_activations(self, module, input, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()

    def generate(self, input_tensor: torch.Tensor, target_class: int = None):
        """
        Returns:
            cam_normalized  : np.ndarray float32 [0,1], shape (H, W)
            pred_class      : int
            confidence      : float
            probs           : np.ndarray float32, shape (5,)
        """
        self.model.zero_grad()
        # Enable grad for backward pass through the model
        with torch.enable_grad():
            logits = self.model(input_tensor)                    # forward
            probs_t = torch.softmax(logits.detach(), dim=1).squeeze()
            pred_class = int(torch.argmax(probs_t).item())
            confidence = float(probs_t[pred_class].item())

            cls = pred_class if target_class is None else target_class
            score = logits[0, cls]
            score.backward()                                     # backward

        # Sanity: gradients must be non-zero
        assert self._gradients is not None, "Gradients not captured"
        assert self._activations is not None, "Activations not captured"

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # GAP of grads
        cam = (weights * self._activations).sum(dim=1).squeeze()  # weighted sum
        cam = torch.relu(cam)                                      # ReLU

        cam_np = cam.detach().cpu().numpy()
        assert not np.isnan(cam_np).any(), "NaN in CAM"
        assert not np.isinf(cam_np).any(), "Inf in CAM"

        # Normalize
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, pred_class, confidence, probs_t.detach().cpu().numpy()


def load_image(image_path: str):
    """Returns (PIL RGB image, original np.ndarray uint8 HxWx3)."""
    img_pil = Image.open(image_path).convert("RGB")
    img_np = np.array(img_pil)
    return img_pil, img_np


def preprocess(img_pil: Image.Image, device: torch.device) -> torch.Tensor:
    tensor = INFERENCE_TRANSFORM(img_pil).unsqueeze(0).to(device)
    tensor.requires_grad_(False)
    return tensor


def cam_to_heatmap(cam_np: np.ndarray, target_size: tuple) -> np.ndarray:
    """Resize CAM and apply JET colormap. Returns uint8 BGR."""
    h, w = target_size
    cam_resized = cv2.resize(cam_np, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    return heatmap


def overlay_heatmap(heatmap_bgr: np.ndarray, original_rgb: np.ndarray,
                    alpha: float = 0.4) -> np.ndarray:
    """Blend heatmap onto original image. Returns uint8 RGB."""
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(heatmap_bgr, alpha, original_bgr, 1 - alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
