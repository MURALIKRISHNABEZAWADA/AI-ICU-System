"""
AI ICU Early Warning System — FastAPI Backend
"""
import random
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import asyncio
from pathlib import Path

from schemas import (
    VitalsInput, PredictionResponse, BatchRequest,
    ModelInfo, PatientSummary,
)
from model import ICUPredictor
from data_generator import get_live_patient_vitals

# ── Global predictor ───────────────────────────────────────────────────────────
predictor: ICUPredictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = ICUPredictor()
    yield

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI ICU Early Warning System",
    description="Real-time patient deterioration prediction using XGBoost",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND = Path(__file__).parent.parent / "frontend"
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")


# ── REST endpoints ─────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    index = FRONTEND / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "AI ICU Early Warning System", "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict", response_model=PredictionResponse)
async def predict(vitals: VitalsInput):
    """Predict deterioration risk for a single patient."""
    result = predictor.predict(vitals.model_dump())
    result["patient_id"] = vitals.patient_id
    result["probabilities"] = result["probabilities"]
    result["alert"] = result["alert"]
    return result


@app.post("/predict/batch")
async def predict_batch(req: BatchRequest):
    """Predict risk for multiple patients at once."""
    results = []
    for p in req.patients:
        r = predictor.predict(p.model_dump())
        r["patient_id"] = p.patient_id
        results.append(r)
    return {"predictions": results, "count": len(results)}


@app.get("/simulate/patient")
async def simulate_patient(status: str = None):
    """Return a randomly generated patient + prediction (for demos)."""
    vitals = get_live_patient_vitals(force_status=status)
    result = predictor.predict(vitals)
    result["patient_id"] = vitals["patient_id"]
    result["vitals"] = vitals
    return result


@app.get("/simulate/ward")
async def simulate_ward(n: int = 10):
    """Simulate a full ward of n patients."""
    patients = []
    for _ in range(n):
        v = get_live_patient_vitals()
        r = predictor.predict(v)
        r["vitals"] = v
        r["patient_id"] = v["patient_id"]
        patients.append(r)

    critical    = sum(1 for p in patients if p["risk_level"] == 2)
    deteriorating = sum(1 for p in patients if p["risk_level"] == 1)

    return {
        "patients": patients,
        "summary": {
            "total": n,
            "critical": critical,
            "deteriorating": deteriorating,
            "normal": n - critical - deteriorating,
        },
    }


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Return model performance metadata."""
    return predictor.model_info()


@app.get("/model/features")
async def feature_importance():
    """Return top feature importances."""
    fi = predictor.feature_importance()
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
    return {"features": [{"name": k, "importance": round(v, 4)}
                         for k, v in sorted_fi]}


# ── WebSocket live feed ────────────────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.connections.append(ws)

    def disconnect(self, ws: WebSocket):
        self.connections.remove(ws)

    async def broadcast(self, data: dict):
        for ws in self.connections:
            try:
                await ws.send_json(data)
            except Exception:
                pass


manager = ConnectionManager()


@app.websocket("/ws/monitor")
async def ws_monitor(websocket: WebSocket):
    """Stream live patient vitals every 3 seconds."""
    await manager.connect(websocket)
    try:
        while True:
            vitals = get_live_patient_vitals()
            result = predictor.predict(vitals)
            result["vitals"]     = vitals
            result["patient_id"] = vitals["patient_id"]
            result["timestamp"]  = datetime.utcnow().isoformat()
            await websocket.send_json(result)
            await asyncio.sleep(3)
    except WebSocketDisconnect:
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
