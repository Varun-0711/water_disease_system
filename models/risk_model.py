"""
risk_model.py – LSTM + Random Forest risk prediction model.

Two model variants:
    1. LSTMRiskModel  : Sequence model for time-series water/patient data
    2. RandomForestRisk: Tabular model for static feature vectors (faster)

Outputs:
    - risk_score  : float 0–1
    - risk_level  : 'Low' | 'Medium' | 'High'

Training:
    Run models/train_risk.py to train and serialise:
        models/risk_lstm_model.pt
        models/risk_rf_model.pkl
"""

import torch
import torch.nn as nn
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  LSTM Risk Model
# ─────────────────────────────────────────────────────────────────────────────
class LSTMRiskModel(nn.Module):
    """
    LSTM-based risk prediction from multi-variate time-series input.

    Input:
        x : [B, SEQ_LEN, INPUT_DIM]
            Each timestep has features:
                [quality_score, turbidity, TDS, pH, case_count, rainfall]

    Output:
        [B, 1] — outbreak risk probability (sigmoid output)

    Architecture:
        LSTM(2 layers) → Last hidden state → FC → Dropout → FC(1) → Sigmoid
    """

    def __init__(
        self,
        input_dim:  int = 6,   # features per time step
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout:    float = 0.3,
    ):
        super(LSTMRiskModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : [B, SEQ_LEN, INPUT_DIM]
        Returns:
            [B, 1] risk probability
        """
        _, (h_n, _) = self.lstm(x)  # h_n: [num_layers, B, hidden]
        last_hidden  = h_n[-1]      # [B, hidden] — last layer's hidden state
        return self.head(last_hidden)


# ─────────────────────────────────────────────────────────────────────────────
#  Risk Level Classifier
# ─────────────────────────────────────────────────────────────────────────────
def classify_risk(probability: float) -> str:
    """
    Convert a risk probability (0–1) to a human-readable risk level.

    Thresholds:
        >= 0.70 → High
        >= 0.40 → Medium
        <  0.40 → Low
    """
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"


# ─────────────────────────────────────────────────────────────────────────────
#  Synthetic Dataset Generator for Training
# ─────────────────────────────────────────────────────────────────────────────
def generate_risk_training_data(
    n_samples: int = 1000,
    seq_len:   int = 14,    # 14-day rolling window
    input_dim: int = 6,
) -> tuple:
    """
    Generate synthetic training data for the LSTM risk model.

    Each sample is a 14-day sequence of:
        [quality_score(norm), turbidity(norm), TDS(norm), pH(norm),
         case_count(norm), rainfall(norm)]

    Label:
        Binary 0/1 where 1 = outbreak (risk > 0.7)
        Deterministically derived from input features.

    Returns:
        X : Tensor [N, SEQ_LEN, INPUT_DIM]  — feature sequences
        y : Tensor [N, 1]                   — outbreak labels (0 or 1)
    """
    X_list = []
    y_list = []

    for _ in range(n_samples):
        # Random base-level environmental conditions
        water_quality = np.random.uniform(0.2, 1.0)   # normalised 0–1
        rainfall      = np.random.uniform(0.0, 1.0)
        population    = np.random.uniform(0.3, 1.0)

        seq = []
        for t in range(seq_len):
            # Add temporal variation (simulates multi-day monitoring)
            qs        = np.clip(water_quality + np.random.normal(0, 0.05), 0, 1)
            turb      = np.clip((1 - qs) + np.random.normal(0, 0.05), 0, 1)
            tds_n     = np.clip(turb * 0.8 + np.random.normal(0, 0.05), 0, 1)
            ph_n      = np.clip(0.5 + (1 - qs) * 0.3 + np.random.normal(0, 0.02), 0, 1)
            case_n    = np.clip(population * (1 - qs) * rainfall + np.random.normal(0, 0.05), 0, 1)
            rain_n    = np.clip(rainfall + np.random.normal(0, 0.05), 0, 1)
            seq.append([qs, turb, tds_n, ph_n, case_n, rain_n])

        # Label: high risk if low water quality + high rainfall + some cases
        risk = (1 - water_quality) * 0.4 + rainfall * 0.35 + population * 0.25
        label = 1 if risk > 0.55 else 0

        X_list.append(seq)
        y_list.append([label])

    X = torch.tensor(X_list, dtype=torch.float32)
    y = torch.tensor(y_list, dtype=torch.float32)

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
#  Random Forest Feature Data Generator (for tabular RF training)
# ─────────────────────────────────────────────────────────────────────────────
def generate_rf_training_data(n_samples: int = 2000) -> tuple:
    """
    Generate tabular training data for the Random Forest classifier.

    Features (one row per sample):
        [avg_quality_score, avg_turbidity, avg_ph, total_cases, rainfall_mm, population_density]

    Label:
        0 = Low/Medium risk, 1 = High risk

    Returns:
        X : ndarray [N, 6]
        y : ndarray [N]  (0 or 1)
    """
    X_list = []
    y_list = []

    for _ in range(n_samples):
        qs    = np.random.uniform(10, 100)    # quality score 0–100
        turb  = np.random.uniform(0.1, 30)   # NTU
        ph    = np.random.uniform(5.5, 9.5)
        cases = np.random.randint(0, 300)
        rain  = np.random.uniform(0, 250)    # mm
        dens  = np.random.uniform(100, 3000) # persons/km²

        # Rule-based label (simulates expert knowledge)
        risk = (
            (1 - qs / 100) * 0.35 +
            min(turb / 30, 1.0) * 0.25 +
            min(cases / 300, 1.0) * 0.25 +
            min(rain / 250, 1.0) * 0.15
        )
        label = 1 if risk > 0.50 else 0

        X_list.append([qs, turb, ph, cases, rain, dens])
        y_list.append(label)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)
