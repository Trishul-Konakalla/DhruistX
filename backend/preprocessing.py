"""
preprocessing.py - Exact M2/M3 inference preprocessing for DhrustiX backend.
No training augmentation. Deterministic.
"""

import io
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def validate_and_decode(file_bytes: bytes, content_type: str) -> Image.Image:
    """
    Validate and decode uploaded image bytes.
    Returns PIL RGB image.
    Raises ValueError with user-friendly message on failure.
    """
    if len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"File too large. Maximum size is 10 MB.")
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(f"Unsupported file type '{content_type}'. Use JPG or PNG.")

    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()  # check for corruption
    except Exception:
        raise ValueError("Image file is corrupted or cannot be decoded.")

    # Re-open after verify (verify closes the file)
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception:
        raise ValueError("Could not convert image to RGB.")

    w, h = img.size
    if w < 10 or h < 10:
        raise ValueError("Image dimensions are too small.")

    # Check not blank (mean pixel value check)
    arr = np.array(img)
    if arr.std() < 1.0:
        raise ValueError("Image appears to be blank or uniform.")

    return img


def preprocess_for_inference(img_pil: Image.Image, device: torch.device) -> torch.Tensor:
    """Apply M2 inference transforms and return batched tensor on device."""
    tensor = INFERENCE_TRANSFORM(img_pil).unsqueeze(0).to(device)
    return tensor


def pil_to_numpy_rgb(img_pil: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to uint8 numpy array HxWxC."""
    return np.array(img_pil)
