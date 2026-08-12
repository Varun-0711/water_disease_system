"""
gan_simulator.py – Conditional GAN for synthetic outbreak curve generation.

Architecture:
    Generator  G(condition, noise) → synthetic epidemic curve (T timesteps)
    Discriminator D(curve, condition) → real or fake probability

Condition vector (6 features):
    [water_quality_score, rainfall, population_density,
     prev_cases, season_flag, urbanization]

Output:
    Generator   → T-length outbreak curve (e.g., daily case counts for 30 days)
    Discriminator → scalar probability (0=fake, 1=real)

Training:
    Run models/train_gan.py to train and save:
        models/gan_generator.pt
        models/gan_discriminator.pt

Paper reference:
    Mirza & Osindero (2014) - Conditional Generative Adversarial Nets
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
#  Generator
# ─────────────────────────────────────────────────────────────────────────────
class Generator(nn.Module):
    """
    Conditional Generator: G(condition, noise) → outbreak_curve

    Takes:
        condition : [B, condition_dim]   (environmental features)
        noise     : [B, noise_dim]       (random latent vector)

    Returns:
        curve     : [B, output_dim]      (synthetic daily case counts, normalised)

    Architecture:
        Concatenate(condition, noise) → FC(hidden) → ReLU → BN →
        FC(hidden) → ReLU → BN → FC(output_dim) → ReLU
    """

    def __init__(
        self,
        condition_dim: int = 6,
        noise_dim:     int = 32,
        hidden_dim:    int = 128,
        output_dim:    int = 30,
    ):
        super(Generator, self).__init__()

        self.condition_dim = condition_dim
        self.noise_dim     = noise_dim
        self.output_dim    = output_dim

        input_dim = condition_dim + noise_dim

        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 2
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),

            # Output layer → outbreak curve (normalised 0–1)
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),  # Case counts are non-negative
        )

    def forward(self, condition: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            condition : [B, condition_dim]
            noise     : [B, noise_dim]  — generated randomly if None

        Returns:
            [B, output_dim] normalised outbreak curve
        """
        if noise is None:
            noise = torch.randn(condition.size(0), self.noise_dim, device=condition.device)

        x = torch.cat([condition, noise], dim=1)
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
#  Discriminator
# ─────────────────────────────────────────────────────────────────────────────
class Discriminator(nn.Module):
    """
    Conditional Discriminator: D(curve, condition) → real probability

    Takes:
        curve     : [B, output_dim]     (real or synthetic outbreak curve)
        condition : [B, condition_dim]  (same environmental context)

    Returns:
        [B, 1] probability that the curve is REAL (not generated)

    Architecture:
        Concatenate(curve, condition) → FC → LeakyReLU → Dropout →
        FC → LeakyReLU → FC(1) → Sigmoid
    """

    def __init__(
        self,
        condition_dim: int = 6,
        input_dim:     int = 30,   # Must match Generator.output_dim
        hidden_dim:    int = 128,
    ):
        super(Discriminator, self).__init__()

        net_input = input_dim + condition_dim

        self.net = nn.Sequential(
            nn.Linear(net_input, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, curve: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            curve     : [B, input_dim]
            condition : [B, condition_dim]

        Returns:
            [B, 1] probability of being real
        """
        x = torch.cat([curve, condition], dim=1)
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
#  Synthetic Training Data Generator
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_outbreak_data(
    n_samples:      int = 500,
    condition_dim:  int = 6,
    output_dim:     int = 30,
) -> tuple:
    """
    Generate synthetic (condition, outbreak_curve) pairs for GAN training.

    Since real labelled outbreak data is scarce, we use a parameterised
    SIR-like model to generate plausible epidemic curves as ground truth.

    Condition features:
        0: water_quality_score (0–1, normalised)
        1: rainfall_mm         (0–1, normalised / 200)
        2: population_density  (0–1, normalised / 2000)
        3: prev_cases          (0–1, normalised / 100)
        4: season_flag         (0=dry, 1=monsoon)
        5: urban_rural         (0=rural, 1=urban)

    Curve:
        Daily case counts for `output_dim` days using Gaussian epidemic curve.

    Returns:
        conditions : Tensor [N, condition_dim]
        curves     : Tensor [N, output_dim]     (normalised 0–1)
    """
    import math
    import numpy as np

    conditions = []
    curves     = []

    for _ in range(n_samples):
        # Random condition
        cond = np.random.uniform(0, 1, condition_dim).tolist()
        water_quality = cond[0]   # High = clean
        rainfall      = cond[1]   # High = monsoon risk
        prev_cases    = cond[3]   # High = existing burden

        # Derive epidemic parameters from condition
        # Lower water quality AND higher rainfall → higher R0
        R0       = 0.5 + (1 - water_quality) * 2.0 + rainfall * 1.5
        peak_day = output_dim // 3 + int(water_quality * output_dim // 4)
        spread   = max(3, output_dim // 5)

        # Gaussian epidemic curve
        days  = np.arange(output_dim)
        curve = prev_cases * R0 * np.exp(-0.5 * ((days - peak_day) / spread) ** 2)
        curve = np.clip(curve / (prev_cases * R0 + 1e-6), 0, 1)  # Normalise 0–1

        conditions.append(cond)
        curves.append(curve.tolist())

    conditions_t = torch.tensor(conditions, dtype=torch.float32)
    curves_t     = torch.tensor(curves,     dtype=torch.float32)

    return conditions_t, curves_t
