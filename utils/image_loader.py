"""
image_loader.py – OpenCV + PyTorch image preprocessing for water sample photos.

Usage:
    from utils.image_loader import preprocess_image
    tensor = preprocess_image("data/water_images/sample.jpg")
    # Returns: Tensor [1, 3, 224, 224] normalised to [0, 1]
"""

import os
import cv2
import numpy as np
import torch


# ── Standard image size expected by the CNN model ────────────────────────────
TARGET_SIZE = (224, 224)

# ── Channel-wise normalisation constants (ImageNet-like values) ───────────────
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_path: str, normalize: bool = True) -> torch.Tensor:
    """
    Load and preprocess a water sample image for CNN inference.

    Steps:
        1. Read image with OpenCV (BGR format)
        2. Convert BGR → RGB
        3. Resize to 224×224
        4. Convert to float32 and scale to [0, 1]
        5. Apply channel-wise normalisation (mean/std)
        6. Convert [H, W, C] → [C, H, W] → add batch dimension [1, C, H, W]

    Args:
        image_path : Absolute or relative path to the image file
        normalize  : If True, apply ImageNet-style normalisation

    Returns:
        Tensor of shape [1, 3, 224, 224]

    Raises:
        FileNotFoundError  : If image file does not exist
        ValueError         : If OpenCV fails to load the image
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read image (BGR)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"OpenCV failed to read: {image_path}. "
                         f"Supported formats: JPEG, PNG, BMP, TIFF")

    # BGR → RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize to model input size
    img_resized = cv2.resize(img_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # Scale to [0, 1]
    img_float = img_resized.astype(np.float32) / 255.0

    # Optional: ImageNet normalisation
    if normalize:
        img_float = (img_float - MEAN) / STD

    # HWC → CHW → [1, C, H, W]
    img_chw   = np.transpose(img_float, (2, 0, 1))
    img_tensor = torch.tensor(img_chw, dtype=torch.float32).unsqueeze(0)

    return img_tensor


def load_water_images_from_folder(folder_path: str) -> list:
    """
    Load all supported images from a folder for batch processing.

    Args:
        folder_path : Path to the directory containing water images

    Returns:
        List of dicts: [{"path": str, "tensor": Tensor [1,3,224,224]}, ...]
    """
    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    results = []

    if not os.path.isdir(folder_path):
        return results

    for fname in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in SUPPORTED_EXTS:
            continue
        full_path = os.path.join(folder_path, fname)
        try:
            tensor = preprocess_image(full_path)
            results.append({"path": full_path, "filename": fname, "tensor": tensor})
        except Exception as e:
            print(f"⚠️  Skipping {fname}: {e}")

    return results


def get_image_statistics(image_path: str) -> dict:
    """
    Compute basic image statistics for quick heuristic analysis
    without running the full CNN.

    Returns:
        dict with mean_rgb, std_rgb, brightness, and estimated_turbidity
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return {}

    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rs   = cv2.resize(img_rgb, (224, 224))
    img_f    = img_rs.astype(np.float32) / 255.0

    mean_rgb = img_f.mean(axis=(0, 1)).tolist()
    std_rgb  = img_f.std(axis=(0, 1)).tolist()

    # Brightness: mean of all channels
    brightness = float(np.mean(img_f))

    # Grey-level co-occurrence based turbidity estimate
    gray     = cv2.cvtColor(img_rs, cv2.COLOR_RGB2GRAY).astype(np.float32)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    est_turbidity = max(0.1, 50.0 / (laplacian_var + 1.0))

    return {
        "mean_rgb":          mean_rgb,
        "std_rgb":           std_rgb,
        "brightness":        round(brightness, 4),
        "estimated_turbidity": round(est_turbidity, 2),
        "laplacian_variance": round(laplacian_var, 2),
    }
