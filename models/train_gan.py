"""
train_gan.py – Standalone training script for the Conditional GAN.

Usage:
    cd d:\\kpr anti\\water_disease_system
    python models/train_gan.py --epochs 100 --batch_size 64 --lr 0.0002

Output:
    models/gan_generator.pt
    models/gan_discriminator.pt
    models/gan_loss_history.png

How to Fine-Tune:
    1. Collect real outbreak data (daily case counts per ward + environmental data)
    2. Format as (condition_vector, daily_case_curve) pairs in a CSV
    3. Replace generate_synthetic_outbreak_data() call below with real CSV loader
    4. Adjust CONDITION_DIM if adding new features (e.g., humidity, hospital admissions)
    5. Increase epochs to 300–500 for better convergence
    6. Monitor discriminator loss: if D_loss → 0 quickly, real data is too simple

Dataset Preparation:
    Required columns in real_outbreak_data.csv:
        water_quality_norm, rainfall_norm, population_norm, prev_cases_norm,
        season_flag, urban_rural,
        day_1, day_2, ..., day_30   ← daily case counts (normalised)

Model Evaluation:
    - Generator loss should converge towards Discriminator loss
    - Visual: plot generated curves vs real curves for qualitative check
    - FID score (Frechet Inception Distance) for quantitative evaluation
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — safe for server use
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

# ── Add project root to path so relative imports work when run standalone ─────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.gan_simulator import Generator, Discriminator, generate_synthetic_outbreak_data

# ── Constants ─────────────────────────────────────────────────────────────────
CONDITION_DIM = 6
NOISE_DIM     = 32
OUTPUT_DIM    = 30   # 30-day outbreak curve
HIDDEN_DIM    = 128

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR     = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

GEN_SAVE_PATH  = os.path.join(MODEL_DIR, "gan_generator.pt")
DISC_SAVE_PATH = os.path.join(MODEL_DIR, "gan_discriminator.pt")
PLOT_SAVE_PATH = os.path.join(MODEL_DIR, "gan_loss_history.png")


# ─────────────────────────────────────────────────────────────────────────────
def train_gan(epochs: int = 100, batch_size: int = 64, lr: float = 0.0002, n_samples: int = 2000):
    """
    Train the Conditional GAN.

    Training Protocol (standard GAN two-step):
        Step 1 — Train Discriminator:
            Real samples → D should output 1
            Fake samples (from G) → D should output 0
        Step 2 — Train Generator:
            Feed fake samples to D, but label them as real (1)
            Generator learns to fool the Discriminator

    Args:
        epochs    : Number of full passes over the training data
        batch_size: Samples per gradient step
        lr        : Learning rate for both Adam optimisers
        n_samples : Number of synthetic training samples to generate
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Training on: {device}")
    print(f"📊 Generating {n_samples} synthetic outbreak samples...")

    # ── Data ─────────────────────────────────────────────────────────────────
    conditions, real_curves = generate_synthetic_outbreak_data(n_samples, CONDITION_DIM, OUTPUT_DIM)
    dataset    = TensorDataset(conditions.to(device), real_curves.to(device))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ── Models ───────────────────────────────────────────────────────────────
    G = Generator(CONDITION_DIM, NOISE_DIM, HIDDEN_DIM, OUTPUT_DIM).to(device)
    D = Discriminator(CONDITION_DIM, OUTPUT_DIM, HIDDEN_DIM).to(device)

    # ── Optimisers & Loss ─────────────────────────────────────────────────────
    opt_G    = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D    = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    # ── History ───────────────────────────────────────────────────────────────
    g_losses = []
    d_losses = []

    print(f"\n🚀 Starting GAN training for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0

        for batch_cond, batch_real in dataloader:
            B = batch_cond.size(0)

            real_labels = torch.ones(B, 1,  device=device)
            fake_labels = torch.zeros(B, 1, device=device)

            # ── Step 1: Train Discriminator ───────────────────────────────────
            D.zero_grad()

            # Real samples
            d_real_pred = D(batch_real, batch_cond)
            d_real_loss = criterion(d_real_pred, real_labels)

            # Fake samples (detach to stop G gradient from flowing)
            noise      = torch.randn(B, NOISE_DIM, device=device)
            fake_curves = G(batch_cond, noise).detach()
            d_fake_pred = D(fake_curves, batch_cond)
            d_fake_loss = criterion(d_fake_pred, fake_labels)

            d_loss = (d_real_loss + d_fake_loss) / 2
            d_loss.backward()
            opt_D.step()

            # ── Step 2: Train Generator ───────────────────────────────────────
            G.zero_grad()

            noise        = torch.randn(B, NOISE_DIM, device=device)
            gen_curves   = G(batch_cond, noise)
            g_pred       = D(gen_curves, batch_cond)
            g_loss       = criterion(g_pred, real_labels)  # G wants D to say "real"

            g_loss.backward()
            opt_G.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()

        avg_d = epoch_d_loss / len(dataloader)
        avg_g = epoch_g_loss / len(dataloader)
        d_losses.append(avg_d)
        g_losses.append(avg_g)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:3d}/{epochs}]  D_loss: {avg_d:.4f}  G_loss: {avg_g:.4f}")

    # ── Save Models ───────────────────────────────────────────────────────────
    torch.save(G.state_dict(), GEN_SAVE_PATH)
    torch.save(D.state_dict(), DISC_SAVE_PATH)
    print(f"\n✅ Generator  saved → {GEN_SAVE_PATH}")
    print(f"✅ Discriminator saved → {DISC_SAVE_PATH}")

    # ── Save Loss Plot ────────────────────────────────────────────────────────
    plt.figure(figsize=(10, 4))
    plt.plot(d_losses, label="Discriminator Loss", color="#e74c3c")
    plt.plot(g_losses, label="Generator Loss",     color="#2980b9")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("GAN Training Loss – Outbreak Simulator")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH, dpi=150)
    print(f"📈 Loss plot saved → {PLOT_SAVE_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Outbreak Simulator GAN")
    parser.add_argument("--epochs",     type=int,   default=100,    help="Training epochs")
    parser.add_argument("--batch_size", type=int,   default=64,     help="Batch size")
    parser.add_argument("--lr",         type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--n_samples",  type=int,   default=2000,   help="Synthetic training samples")
    args = parser.parse_args()

    train_gan(args.epochs, args.batch_size, args.lr, args.n_samples)
