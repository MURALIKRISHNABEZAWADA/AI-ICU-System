# 🏥 AI ICU Early Warning System

> Real-time patient deterioration prediction powered by **XGBoost** + **FastAPI** + live WebSocket dashboard.

![CI](https://github.com/muralibezawada/AI-ICU-System/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![Docker](https://img.shields.io/badge/docker-ready-blue)

---

## 📋 Overview

The **AI ICU Early Warning System** monitors ICU patient vitals in real time and predicts deterioration risk using a trained XGBoost classifier. It assigns each patient one of three risk levels:

| Level | Meaning | Action |
|-------|---------|--------|
| 🟢 **Normal** | Stable vitals | Routine monitoring |
| 🟡 **Deteriorating** | Early warning signs | Increase frequency |
| 🔴 **Critical** | Immediate danger | Urgent intervention |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Frontend (HTML/JS)                  │
│  Live Vitals Chart │ Ward Table │ Manual Prediction  │
└──────────────────────────┬──────────────────────────┘
                           │ REST + WebSocket
┌──────────────────────────▼──────────────────────────┐
│              FastAPI Backend (Python)                │
│   /predict   /simulate/ward   /ws/monitor            │
└──────────────────────────┬──────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────┐
│           XGBoost Model (17 features)                │
│   Accuracy ~96%  │  AUC-ROC ~0.99                   │
└─────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Option 1 — Local Python

```bash
# 1. Clone
git clone https://github.com/muralibezawada/AI-ICU-System.git
cd AI-ICU-System

# 2. Install deps
pip install -r backend/requirements.txt

# 3. Run (model trains automatically on first start)
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 4. Open dashboard
open http://localhost:8000
# or open frontend/index.html directly in a browser
```

### Option 2 — Docker

```bash
docker-compose up --build
# Dashboard → http://localhost:8000
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Health check |
| `POST` | `/predict` | Single patient prediction |
| `POST` | `/predict/batch` | Batch prediction |
| `GET`  | `/simulate/patient` | Demo random patient |
| `GET`  | `/simulate/ward?n=15` | Demo ward of n patients |
| `GET`  | `/model/info` | Model accuracy / AUC |
| `GET`  | `/model/features` | Feature importances |
| `WS`   | `/ws/monitor` | Live vitals stream |

Interactive docs: **http://localhost:8000/docs**

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "heart_rate": 88, "systolic_bp": 118, "diastolic_bp": 76,
    "spo2": 97, "temperature": 37.1, "respiratory_rate": 16,
    "gcs": 15, "urine_output": 0.8, "lactate": 1.2,
    "wbc": 7.5, "creatinine": 0.9, "map": 90,
    "age": 62, "gender": 1, "admission_type": 0,
    "hours_in_icu": 24, "news2_score": 2
  }'
```

### Example Response

```json
{
  "risk_level": 0,
  "risk_label": "Normal",
  "confidence": 97.3,
  "probabilities": { "normal": 97.3, "deteriorating": 2.1, "critical": 0.6 },
  "alert": { "level": "LOW", "action": "Routine monitoring" },
  "recommendations": ["Patient stable — continue routine monitoring"]
}
```

---

## 🧠 Model Details

**Algorithm:** XGBoost (multi-class, 3-class)  
**Features (17):**

| Category | Features |
|----------|----------|
| Vitals | Heart Rate, Systolic BP, Diastolic BP, SpO₂, Temp, RR, GCS, MAP |
| Labs | Lactate, WBC, Creatinine, Urine Output |
| Scores | NEWS2 |
| Demographics | Age, Gender, Admission Type, Hours in ICU |

**Performance on held-out test set:**
- Accuracy: ~96%
- AUC-ROC: ~0.99

---

## 🗂️ Project Structure

```
AI-ICU-System/
├── backend/
│   ├── main.py             # FastAPI app + WebSocket
│   ├── model.py            # XGBoost training & inference
│   ├── data_generator.py   # Synthetic ICU data generator
│   ├── schemas.py          # Pydantic request/response models
│   └── requirements.txt
├── frontend/
│   ├── index.html          # Dashboard
│   ├── app.js              # Charts, WebSocket, API calls
│   └── style.css           # Dark theme styles
├── models/                 # Saved model artefacts (auto-generated)
├── data/                   # Training data (auto-generated)
├── tests/
│   └── test_api.py         # pytest test suite
├── .github/workflows/
│   └── ci.yml              # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🧪 Running Tests

```bash
cd backend
python -c "from model import train_model; train_model()"   # train first
pytest ../tests/ -v
```

---

## ⚠️ Disclaimer

This system is built for **educational and research purposes only**. It must **not** be used as a substitute for clinical judgment or professional medical care.

---

## 👨‍💻 Author

**Murali Krishna Bezawada**  
GitHub: [@muralibezawada](https://github.com/muralibezawada)
