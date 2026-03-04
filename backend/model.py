"""
AI ICU Early Warning Model
XGBoost multi-class classifier: Normal / Deteriorating / Critical
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
MODEL_DIR  = BASE_DIR / "models"
DATA_DIR   = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "icu_model.pkl"
SCALER_PATH= MODEL_DIR / "scaler.pkl"
META_PATH  = MODEL_DIR / "model_meta.json"

MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# ── Feature columns ────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "heart_rate", "systolic_bp", "diastolic_bp", "spo2",
    "temperature", "respiratory_rate", "gcs", "urine_output",
    "lactate", "wbc", "creatinine", "map",
    "age", "gender", "admission_type", "hours_in_icu", "news2_score",
]

RISK_LABELS = {0: "Normal", 1: "Deteriorating", 2: "Critical"}
RISK_COLORS = {0: "#22c55e", 1: "#f59e0b", 2: "#ef4444"}


# ── Training ───────────────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame = None):
    """Train XGBoost classifier and persist artefacts."""
    if df is None:
        from data_generator import generate_dataset
        print("Generating synthetic dataset …")
        df = generate_dataset(6000)
        df.to_csv(DATA_DIR / "icu_dataset.csv", index=False)

    X = df[FEATURE_COLS].values
    y = df["risk_level"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob, multi_class="ovr")

    print(f"\n✅ Model trained  acc={acc:.4f}  AUC={auc:.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=list(RISK_LABELS.values())))

    # ── Persist ────────────────────────────────────────────────────────────────
    with open(MODEL_PATH, "wb") as f:  pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)

    fi = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))
    meta = {
        "accuracy": round(acc, 4),
        "auc_roc":  round(auc, 4),
        "n_features": len(FEATURE_COLS),
        "feature_importance": fi,
        "model_version": "1.0.0",
    }
    with open(META_PATH, "w") as f: json.dump(meta, f, indent=2)
    print(f"Saved → {MODEL_DIR}")
    return model, scaler, meta


# ── Inference ──────────────────────────────────────────────────────────────────
class ICUPredictor:
    def __init__(self):
        self.model  = None
        self.scaler = None
        self.meta   = {}
        self._load()

    def _load(self):
        if not MODEL_PATH.exists():
            print("No saved model found — training now …")
            self.model, self.scaler, self.meta = train_model()
            return
        with open(MODEL_PATH,  "rb") as f: self.model  = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: self.scaler = pickle.load(f)
        with open(META_PATH,   "r")  as f: self.meta   = json.load(f)
        print("✅ Model loaded from disk")

    def predict(self, vitals: dict) -> dict:
        """Return risk prediction for one patient record."""
        row = [vitals.get(c, 0) for c in FEATURE_COLS]
        X   = np.array(row).reshape(1, -1)
        X   = self.scaler.transform(X)

        risk_idx  = int(self.model.predict(X)[0])
        proba     = self.model.predict_proba(X)[0].tolist()

        confidence = round(max(proba) * 100, 1)
        alert      = _alert_level(risk_idx, confidence)

        return {
            "risk_level":   risk_idx,
            "risk_label":   RISK_LABELS[risk_idx],
            "risk_color":   RISK_COLORS[risk_idx],
            "confidence":   confidence,
            "probabilities": {
                "normal":        round(proba[0] * 100, 1),
                "deteriorating": round(proba[1] * 100, 1),
                "critical":      round(proba[2] * 100, 1),
            },
            "alert": alert,
            "recommendations": _recommendations(risk_idx, vitals),
        }

    def batch_predict(self, records: list[dict]) -> list[dict]:
        return [self.predict(r) for r in records]

    def feature_importance(self) -> dict:
        return self.meta.get("feature_importance", {})

    def model_info(self) -> dict:
        return {k: v for k, v in self.meta.items()
                if k != "feature_importance"}


# ── Helpers ────────────────────────────────────────────────────────────────────
def _alert_level(risk_idx: int, confidence: float) -> dict:
    levels = [
        {"level": "LOW",      "color": "#22c55e", "action": "Routine monitoring"},
        {"level": "MEDIUM",   "color": "#f59e0b", "action": "Increase monitoring frequency"},
        {"level": "HIGH",     "color": "#ef4444", "action": "Immediate clinical review required"},
    ]
    a = levels[risk_idx].copy()
    if risk_idx == 2 and confidence > 80:
        a["level"]  = "CRITICAL"
        a["action"] = "⚠️ IMMEDIATE INTERVENTION REQUIRED"
    return a


def _recommendations(risk_idx: int, v: dict) -> list[str]:
    recs = []
    if v.get("spo2", 100) < 92:
        recs.append("Consider supplemental oxygen / review ventilation")
    if v.get("systolic_bp", 120) < 90:
        recs.append("Assess for hypotension — consider fluid resuscitation")
    if v.get("heart_rate", 80) > 120:
        recs.append("Tachycardia detected — investigate underlying cause")
    if v.get("gcs", 15) < 9:
        recs.append("Low GCS — assess airway, consider CT head")
    if v.get("lactate", 1.0) > 4.0:
        recs.append("Elevated lactate — assess for sepsis / shock")
    if v.get("temperature", 37) > 38.5:
        recs.append("Fever detected — obtain blood cultures, review antibiotics")
    if risk_idx == 0 and not recs:
        recs.append("Patient stable — continue routine monitoring")
    return recs


# ── CLI entry ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_model()
