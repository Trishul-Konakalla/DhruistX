"""
model_service.py - EfficientNet-B0 model loader for DhrustiX backend.
Loads checkpoint once at startup. Never reloads per request.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
from torchvision.models import efficientnet_b0

# Add project root so gradcam_module is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "models", "efficientnet_b0_best.pth")

CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

LABEL_KEYS = ["no_dr", "mild", "moderate", "severe", "proliferative"]


class ModelService:
    def __init__(self):
        self.model = None
        self.device = None
        self.loaded = False
        self.load_time = None

    def load(self):
        t0 = time.time()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280, 5),
        )
        state = torch.load(CHECKPOINT_PATH, map_location=self.device)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()

        self.model = model
        self.loaded = True
        self.load_time = time.time() - t0
        print(f"[ModelService] Loaded on {self.device} in {self.load_time:.2f}s")
        return self

    def predict(self, tensor: torch.Tensor) -> dict:
        """
        Run inference. Returns dict with class_id, label, confidence, probabilities.
        tensor: preprocessed (1, 3, 224, 224) on correct device.
        """
        with torch.enable_grad():
            logits = self.model(tensor)

        with torch.no_grad():
            probs = torch.softmax(logits.detach(), dim=1).squeeze().cpu().numpy()

        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])

        return {
            "class_id": class_id,
            "label": CLASS_NAMES[class_id],
            "confidence": round(confidence, 4),
            "probabilities": {
                LABEL_KEYS[i]: round(float(probs[i]), 4) for i in range(5)
            },
            "logits": logits,  # kept for Grad-CAM backward pass
        }


# Singleton — loaded once at startup
model_service = ModelService()
