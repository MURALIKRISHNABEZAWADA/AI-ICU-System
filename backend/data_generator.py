import numpy as np
import pandas as pd
import random
from datetime import datetime

NORMAL_RANGES = {
    "heart_rate": (60, 100), "systolic_bp": (90, 140),
    "diastolic_bp": (60, 90), "spo2": (95, 100),
    "temperature": (36.1, 37.2), "respiratory_rate": (12, 20),
    "gcs": (13, 15), "urine_output": (0.5, 1.5),
    "lactate": (0.5, 2.0), "wbc": (4.0, 11.0),
    "creatinine": (0.6, 1.2), "map": (70, 100),
}
DETERIORATING_RANGES = {
    "heart_rate": (101, 140), "systolic_bp": (70, 89),
    "diastolic_bp": (40, 59), "spo2": (85, 94),
    "temperature": (38.5, 40.5), "respiratory_rate": (21, 35),
    "gcs": (8, 12), "urine_output": (0.1, 0.49),
    "lactate": (2.1, 8.0), "wbc": (12.0, 30.0),
    "creatinine": (1.3, 4.0), "map": (50, 69),
}
CRITICAL_RANGES = {
    "heart_rate": (141, 180), "systolic_bp": (40, 69),
    "diastolic_bp": (20, 39), "spo2": (70, 84),
    "temperature": (40.6, 42.0), "respiratory_rate": (36, 50),
    "gcs": (3, 7), "urine_output": (0.0, 0.09),
    "lactate": (8.1, 15.0), "wbc": (0.5, 3.9),
    "creatinine": (4.1, 10.0), "map": (20, 49),
}

def _sample(ranges):
    return {k: round(random.uniform(lo, hi), 2) for k, (lo, hi) in ranges.items()}

def generate_patient_record(patient_id, status="normal"):
    ranges_map = {"normal": NORMAL_RANGES, "deteriorating": DETERIORATING_RANGES, "critical": CRITICAL_RANGES}
    record = _sample(ranges_map.get(status, NORMAL_RANGES))
    record["patient_id"] = f"ICU-{patient_id:04d}"
    record["age"] = random.randint(18, 90)
    record["gender"] = random.choice([0, 1])
    record["admission_type"] = random.choice([0, 1, 2])
    record["hours_in_icu"] = random.randint(1, 720)
    record["timestamp"] = datetime.now().isoformat()
    record["risk_level"] = {"normal": 0, "deteriorating": 1, "critical": 2}[status]
    record["news2_score"] = random.randint(0, 20)
    return record

def generate_dataset(n_samples=5000, seed=42):
    random.seed(seed)
    records = []
    per_class = n_samples // 3
    for status in ["normal", "deteriorating", "critical"]:
        for i in range(per_class):
            records.append(generate_patient_record(i, status))
    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

def get_live_patient_vitals(patient_id=None, force_status=None):
    if patient_id is None:
        patient_id = random.randint(1, 9999)
    status = force_status or random.choices(
        ["normal", "deteriorating", "critical"], weights=[0.6, 0.3, 0.1])[0]
    return generate_patient_record(patient_id, status)
