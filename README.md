# GAN-Based Early Warning System for Water-Borne Diseases
## Coimbatore District, Tamil Nadu

> **Fully offline** · **Runs locally in VS Code** · **No cloud APIs** · **No paid services**

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│               STREAMLIT DASHBOARD  (port 8501)                        │
│  Tab1: Water Quality │ Tab2: Patient Records │ Tab3: GAN Simulator    │
│  Tab4: Risk Prediction              │ Tab5: Alerts & Map              │
└───────────────────────────┬──────────────────────────────────────────┘
                            │  HTTP REST
┌───────────────────────────▼──────────────────────────────────────────┐
│                  FASTAPI BACKEND  (port 8000)                         │
│  /water  │  /patients  │  /predict/risk  │  /predict/gan-sim         │
│                     /alerts                                           │
└───┬─────────────┬────────────────┬────────────────────────────────────┘
    │             │                │
    ▼             ▼                ▼
CNN Water    Conditional       LSTM / RF
(PyTorch)      GAN            Risk Model
               (PyTorch)       (sklearn)
    │             │                │
    └─────────────┴────────────────┘
                  │
           SQLite  water.db
                  │
         /data/ (images + CSVs)
```

---

## Folder Structure

```
water_disease_system/
├── backend/
│   ├── __init__.py
│   ├── main.py              ← FastAPI app entry point
│   ├── database.py          ← SQLAlchemy models (3 tables)
│   ├── water_quality.py     ← Image CNN + manual entry routes
│   ├── patient_records.py   ← CSV ingestion + symptom encoding
│   ├── risk_prediction.py   ← RF/LSTM risk + GAN simulation
│   └── alerts.py            ← Early warning alert logic
├── models/
│   ├── __init__.py
│   ├── cnn_water.py         ← 3-head CNN for water quality
│   ├── gan_simulator.py     ← Conditional GAN (G + D)
│   ├── risk_model.py        ← LSTM + RF models + data generators
│   ├── train_gan.py         ← GAN training script
│   └── train_risk.py        ← Risk model training script
├── utils/
│   ├── __init__.py
│   ├── image_loader.py      ← OpenCV preprocessing
│   ├── symptom_encoder.py   ← Disease keyword detector
│   ├── geo_utils.py         ← Ward name resolver
│   └── metrics.py           ← Confusion matrix, ROC, F1
├── frontend/
│   └── streamlit_app.py     ← Full 5-tab dashboard
├── dashboard/
│   └── coimbatore_wards.geojson  ← 10 ward polygons
├── data/
│   ├── water_images/        ← Drop water sample photos here
│   ├── patient_records/
│   │   └── sample_patients.csv   (50 rows)
│   └── water_quality/
│       └── sample_water_quality.csv (30 rows)
├── requirements.txt
├── README.md
└── ETHICS.md
```

---

## Quick Start

### Step 1 — Set up Python environment

```bash
# From project root
cd "d:\kpr anti\water_disease_system"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows

# Install all dependencies
pip install -r requirements.txt
```

### Step 2 — Start the FastAPI backend

```bash
# From the project root directory:
uvicorn backend.main:app --reload --port 8000
```

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

### Step 3 — Launch the Streamlit dashboard

Open a **second terminal** (keep backend running):

```bash
streamlit run frontend/streamlit_app.py
```

Dashboard: [http://localhost:8501](http://localhost:8501)

---

## Training the Models (Optional but Recommended)

### Train the Risk Prediction Model (Random Forest + LSTM)

```bash
python models/train_risk.py --model both --n_samples 3000
```

Output:
- `models/risk_rf_model.pkl`
- `models/risk_lstm_model.pt`
- `models/risk_confusion_matrix.png`
- `models/risk_metrics.txt`

### Train the GAN Outbreak Simulator

```bash
python models/train_gan.py --epochs 100 --batch_size 64
```

Output:
- `models/gan_generator.pt`
- `models/gan_discriminator.pt`
- `models/gan_loss_history.png`

> **Quick test (5 epochs):** `python models/train_gan.py --epochs 5`

---

## Using the Dashboard

| Tab | What you can do |
|-----|----------------|
| 💧 Water Quality | Upload photo OR fill pH/turbidity/TDS/temp form → get quality score (0–100) |
| 🏥 Patient Records | Upload `sample_patients.csv` → see ward bar chart + daily trend |
| 🤖 GAN Simulator | Set rainfall/population/water quality → generate synthetic epidemic curve |
| ⚠️ Risk Prediction | Click *Predict Risk* → gauge shows probability + level (Low/Medium/High) |
| 🗺️ Alerts & Map | Trigger/view alerts + colour-coded Coimbatore ward map |

---

## Sample Data Templates

### Patient CSV columns (required):
```
patient_id, age, gender, location, date, symptoms, diagnosis, hospital
```
See: `data/patient_records/sample_patients.csv` (50 rows, 6 diseases)

### Water Quality CSV columns:
```
date, ward, location, source, ph, turbidity, tds, temperature, quality_score, risk_level
```
See: `data/water_quality/sample_water_quality.csv` (30 rows)

---

## How to Fine-Tune the GAN

1. Collect real outbreak data: daily case counts per ward + environmental data
2. Format as `(condition_vector, daily_case_curve_values)` in a CSV
3. Edit `models/gan_simulator.py` → replace `generate_synthetic_outbreak_data()` with your CSV loader
4. Add new features to `CONDITION_DIM` if needed (e.g. humidity, hospital admissions)
5. Retrain with more epochs: `python models/train_gan.py --epochs 300 --n_samples 5000`

---

## Dataset Preparation Guidelines

### Water Images
- Collect JPEG/PNG photos of water samples (tap, river, tank)
- Label with: turbidity (measured NTU), color category (clear/brown/green), contamination (yes/no)
- Store in `data/water_images/` — format: `ward_date_label.jpg`
- Minimum recommended: 500 labelled images for reliable CNN training

### Patient Records
- Source from PHC (Primary Health Centre) registers, hospital OPD logs
- Standardise date format to `YYYY-MM-DD`
- Use keywords from supported disease list (see `utils/symptom_encoder.py`)
- Remove PII before storing (anonymise patient_id)

---

## Model Evaluation Metrics

After training, check `models/risk_metrics.txt` for:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions / total |
| **Precision** | TP / (TP + FP) per class |
| **Recall** | TP / (TP + FN) — critical for outbreak detection |
| **F1-Score** | Harmonic mean of precision and recall |
| **ROC-AUC** | Area under ROC curve (1.0 = perfect) |
| **Confusion Matrix** | `models/risk_confusion_matrix.png` |

> For outbreak detection, **Recall** is more important than Precision —  
> missing a real outbreak (False Negative) is worse than a false alarm.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status |
| POST | `/water/manual` | Manual water quality entry |
| POST | `/water/image` | Upload + CNN analysis |
| GET | `/water/history` | Water readings history |
| POST | `/patients/upload` | Upload patient CSV |
| GET | `/patients/summary` | Ward-wise case aggregation |
| POST | `/predict/risk` | Predict outbreak risk score |
| POST | `/predict/gan-sim` | Run GAN simulation |
| POST | `/alerts/check` | Check and trigger alert |
| GET | `/alerts/history` | All stored alerts |
| GET | `/alerts/latest` | Most recent active alert |

Full interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Backend not reachable | Start: `uvicorn backend.main:app --reload` |
| GAN/CNN not trained | Models use heuristic fallback — train with scripts above |
| OpenCV error on image | Ensure image is valid JPEG/PNG, not corrupted |
| SQLite error | Delete `water.db` and restart backend to recreate |

---

## Deployment (Local VS Code)

1. Open `d:\kpr anti\water_disease_system` in VS Code
2. Terminal 1: `uvicorn backend.main:app --reload --port 8000`
3. Terminal 2: `streamlit run frontend/streamlit_app.py`
4. Open [http://localhost:8501](http://localhost:8501) in your browser
5. All data stored locally in `water.db` and `/data/`

---

*Built for Coimbatore District public health research. See ETHICS.md for responsible use guidelines.*
