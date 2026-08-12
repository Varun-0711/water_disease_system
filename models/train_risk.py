"""
train_risk.py – Training script for the Risk Prediction model.

Trains BOTH:
    1. Random Forest classifier (fast, explainable, good for tabular data)
    2. LSTM classifier (for sequential time-series water + patient data)

Usage:
    cd d:\\kpr anti\\water_disease_system
    python models/train_risk.py --model rf      (trains Random Forest)
    python models/train_risk.py --model lstm    (trains LSTM)
    python models/train_risk.py --model both    (trains both — default)

Output:
    models/risk_rf_model.pkl        (sklearn Random Forest)
    models/risk_lstm_model.pt       (PyTorch LSTM)
    models/risk_confusion_matrix.png
    models/risk_metrics.txt

Model Evaluation:
    - Accuracy, Precision, Recall, F1-Score (printed and saved to file)
    - Confusion matrix (saved as PNG)
    - ROC-AUC score
"""

import os
import sys
import argparse
import pickle
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.risk_model import (
    LSTMRiskModel,
    generate_rf_training_data,
    generate_risk_training_data,
    classify_risk,
)

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

RF_MODEL_PATH      = os.path.join(MODEL_DIR, "risk_rf_model.pkl")
LSTM_MODEL_PATH    = os.path.join(MODEL_DIR, "risk_lstm_model.pt")
CM_PLOT_PATH       = os.path.join(MODEL_DIR, "risk_confusion_matrix.png")
METRICS_PATH       = os.path.join(MODEL_DIR, "risk_metrics.txt")


# ─────────────────────────────────────────────────────────────────────────────
#  Random Forest Training
# ─────────────────────────────────────────────────────────────────────────────
def train_random_forest(n_samples: int = 3000, n_estimators: int = 200):
    """
    Train a Random Forest classifier on synthetic tabular risk data.

    Steps:
        1. Generate synthetic (features, labels) pairs
        2. Train/test split (80/20)
        3. Fit RandomForestClassifier
        4. Evaluate and print metrics
        5. Save model + confusion matrix

    Features: [quality_score, turbidity, ph, cases, rainfall, population_density]
    Label:    0 = Low/Medium risk, 1 = High risk
    """
    print("🌳 Training Random Forest Risk Model...")
    print(f"   Generating {n_samples} synthetic training samples...")

    X, y = generate_rf_training_data(n_samples)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators  = n_estimators,
        max_depth     = 10,
        min_samples_leaf = 5,
        random_state  = 42,
        n_jobs        = -1,
        class_weight  = "balanced",  # Handle class imbalance
    )
    rf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Low/Medium", "High"])
    auc    = roc_auc_score(y_test, y_prob)
    cm     = confusion_matrix(y_test, y_pred)

    metrics_text = (
        f"=== Random Forest Risk Model Evaluation ===\n"
        f"Accuracy : {acc:.4f}\n"
        f"ROC-AUC  : {auc:.4f}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    print(metrics_text)

    # ── Save Confusion Matrix Plot ────────────────────────────────────────────
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Low/Medium", "High"],
        yticklabels=["Low/Medium", "High"],
    )
    plt.title("Risk Model – Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150)
    print(f"📊 Confusion matrix saved → {CM_PLOT_PATH}")

    # ── Save Metrics Text ────────────────────────────────────────────────────
    with open(METRICS_PATH, "w") as f:
        f.write(metrics_text)
    print(f"📝 Metrics saved → {METRICS_PATH}")

    # ── Save Model ────────────────────────────────────────────────────────────
    with open(RF_MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    print(f"✅ Random Forest model saved → {RF_MODEL_PATH}")

    return rf


# ─────────────────────────────────────────────────────────────────────────────
#  LSTM Training
# ─────────────────────────────────────────────────────────────────────────────
def train_lstm(
    n_samples:  int   = 2000,
    seq_len:    int   = 14,
    epochs:     int   = 50,
    batch_size: int   = 64,
    lr:         float = 0.001,
):
    """
    Train the LSTM risk model on synthetic time-series sequences.

    Each sequence = 14 days of: [quality, turbidity, TDS, pH, cases, rainfall]
    Label = 1 if high-risk conditions, 0 otherwise.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔁 Training LSTM Risk Model (device: {device})...")
    print(f"   Generating {n_samples} × {seq_len}-day sequence samples...")

    X, y = generate_risk_training_data(n_samples, seq_len)

    # Train/test split (tensor version)
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split].to(device), X[split:].to(device)
    y_train, y_test = y[:split].to(device), y[split:].to(device)

    dataset    = TensorDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = LSTMRiskModel(input_dim=6, hidden_dim=64, num_layers=2).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    # ── Training Loop ─────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in dataloader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:3d}/{epochs}]  Loss: {epoch_loss / len(dataloader):.4f}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        test_probs = model(X_test).cpu().numpy().flatten()
        test_preds = (test_probs >= 0.5).astype(int)
        test_true  = y_test.cpu().numpy().flatten().astype(int)

    acc = accuracy_score(test_true, test_preds)
    print(f"\n   LSTM Test Accuracy: {acc:.4f}")
    print(classification_report(test_true, test_preds, target_names=["Low/Medium", "High"]))

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), LSTM_MODEL_PATH)
    print(f"✅ LSTM model saved → {LSTM_MODEL_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Risk Prediction Models")
    parser.add_argument("--model",      choices=["rf", "lstm", "both"], default="both")
    parser.add_argument("--n_samples",  type=int,   default=3000)
    parser.add_argument("--epochs",     type=int,   default=50,  help="LSTM epochs")
    parser.add_argument("--lr",         type=float, default=0.001)
    args = parser.parse_args()

    if args.model in ("rf", "both"):
        train_random_forest(n_samples=args.n_samples)

    if args.model in ("lstm", "both"):
        train_lstm(n_samples=args.n_samples, epochs=args.epochs, lr=args.lr)

    print("\n🎉 Risk model training complete!")
