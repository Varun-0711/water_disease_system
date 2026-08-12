"""
cnn_water.py – Convolutional Neural Network for water quality estimation.

Architecture:
    3 convolutional blocks → GlobalAvgPool → FC layers → 3-output head

Outputs (for a 224×224 RGB water image):
    turbidity          : estimated NTU value (0–50)
    color_index        : brownish/greenish index (0–255)
    contamination_score: probability of visible contamination (0–1)

Training:
    Run models/train_cnn.py (or use synthetic image data).
    Saved as models/cnn_water.pt

Usage:
    from models.cnn_water import analyze_water_image
    result = analyze_water_image(img_tensor)   # img_tensor: [1, 3, 224, 224]
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
#  Model Architecture
# ─────────────────────────────────────────────────────────────────────────────
class WaterQualityCNN(nn.Module):
    """
    Lightweight CNN designed to work on local hardware without GPU.

    Architecture:
        Block 1: Conv(3→32, 3×3) → BN → ReLU → MaxPool
        Block 2: Conv(32→64, 3×3) → BN → ReLU → MaxPool
        Block 3: Conv(64→128, 3×3) → BN → ReLU → AdaptiveAvgPool(4×4)
        FC:      Flatten → Linear(2048→256) → ReLU → Dropout(0.3)
        Heads:
            turbidity_head     : Linear(256→1) → ReLU (0–50 NTU)
            color_head         : Linear(256→1) → Sigmoid * 255
            contamination_head : Linear(256→1) → Sigmoid (0–1)
    """

    def __init__(self):
        super(WaterQualityCNN, self).__init__()

        # ── Convolutional Blocks ──────────────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 224→112
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 112→56
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)), # → 128×4×4 = 2048
        )

        # ── Fully Connected Backbone ──────────────────────────────────────────
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # ── Output Heads (multi-task) ─────────────────────────────────────────
        self.turbidity_head      = nn.Linear(256, 1)   # → NTU (clipped 0–50)
        self.color_head          = nn.Linear(256, 1)   # → 0–255
        self.contamination_head  = nn.Linear(256, 1)   # → 0–1 probability

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: Image tensor [B, 3, 224, 224], values in [0, 1]

        Returns:
            turbidity          [B, 1]
            color_index        [B, 1]
            contamination_score[B, 1]
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.fc(x)

        turbidity    = F.relu(self.turbidity_head(x)) * 50       # 0–50 NTU
        color_index  = torch.sigmoid(self.color_head(x)) * 255   # 0–255
        contam       = torch.sigmoid(self.contamination_head(x)) # 0–1

        return turbidity, color_index, contam


# ─────────────────────────────────────────────────────────────────────────────
#  Model Loader and Inference Helper
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "cnn_water.pt")

_cnn_model = None  # Module-level singleton to avoid reloading


def _load_cnn_model() -> WaterQualityCNN:
    """Load the CNN model from disk (once) and return it in eval mode."""
    global _cnn_model
    if _cnn_model is None:
        model = WaterQualityCNN()
        if os.path.exists(MODEL_PATH):
            state = torch.load(MODEL_PATH, map_location="cpu")
            model.load_state_dict(state)
            print(f"✅ CNN model loaded from {MODEL_PATH}")
        else:
            print(f"⚠️  CNN model weights not found at {MODEL_PATH}. Using random weights.")
            print("    Run `python models/train_cnn.py` to train the model.")
        model.eval()
        _cnn_model = model
    return _cnn_model


def analyze_water_image(img_tensor: torch.Tensor) -> dict:
    """
    Run CNN inference on a pre-processed water image tensor.

    Args:
        img_tensor: Tensor of shape [1, 3, 224, 224], normalised to [0, 1]

    Returns:
        dict with turbidity, color_index, contamination_score (all as Python floats)
    """
    model = _load_cnn_model()
    with torch.no_grad():
        turb, color, contam = model(img_tensor)

    return {
        "turbidity":           float(turb.squeeze()),
        "color_index":         float(color.squeeze()),
        "contamination_score": float(contam.squeeze()),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Quick Synthetic Training Data Generator (for demo training)
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_training_batch(batch_size: int = 8):
    """
    Generate a synthetic training batch when real labelled images are unavailable.

    Strategy:
        - Random RGB images tinted towards blue (clean) or brown (dirty)
        - Labels are derived from the brown channel intensity

    Returns:
        images  : Tensor [B, 3, 224, 224]
        labels  : Tensor [B, 3]  → (turbidity, color_index, contamination)
    """
    import torch
    import numpy as np

    images  = []
    labels  = []

    for _ in range(batch_size):
        # Contamination level 0–1 (random)
        contam = float(np.random.random())

        # Create a brownish tint for contaminated water, blue for clean
        r = int(30 + contam * 200)
        g = int(60 + (1 - contam) * 100)
        b = int(200 - contam * 150)

        # Create uniform-colour image with noise
        img = np.ones((224, 224, 3), dtype=np.float32)
        img[:, :, 0] = r / 255.0 + np.random.normal(0, 0.05, (224, 224))
        img[:, :, 1] = g / 255.0 + np.random.normal(0, 0.05, (224, 224))
        img[:, :, 2] = b / 255.0 + np.random.normal(0, 0.05, (224, 224))
        img = np.clip(img, 0, 1)

        images.append(img.transpose(2, 0, 1))  # [C, H, W]

        # Synthetic labels
        turbidity   = contam * 50            # 0–50 NTU
        color_index = r                      # 0–255 (red channel → brownishness)
        labels.append([turbidity, color_index, contam])

    images_t = torch.tensor(np.array(images), dtype=torch.float32)
    labels_t = torch.tensor(np.array(labels), dtype=torch.float32)

    return images_t, labels_t
