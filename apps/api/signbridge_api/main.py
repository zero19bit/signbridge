from __future__ import annotations
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import SamplePayload, SampleResponse
from .features import resample_frames, SEQ_LEN
from .model import SignModel

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data"
SAMPLES_FILE = DATA_DIR / "samples.jsonl"
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SignBridge API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
recognizer = SignModel()

@app.get("/health")
def health():
    return {"ok": True, "service": "signbridge-api", "model_loaded": recognizer.loaded}

@app.get("/api/v1/model/status")
def model_status():
    return {"loaded": recognizer.loaded, "classes": recognizer.labels, "error": recognizer.error}

@app.post("/api/v1/samples", response_model=SampleResponse)
def save_sample(payload: SamplePayload):
    if not payload.consent:
        raise HTTPException(status_code=400, detail="ذخیره نمونه بدون رضایت مجاز نیست.")
    if len(payload.frames) < 8:
        raise HTTPException(status_code=400, detail="برای آموزش، حداقل ۸ فریم لازم است.")
    record = {
        "sample_id": str(uuid4()),
        "label": payload.label.strip(),
        "consent": True,
        "created_at": int(time.time()),
        "frames": [frame.model_dump() for frame in payload.frames],
    }
    with SAMPLES_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with SAMPLES_FILE.open("r", encoding="utf-8") as handle:
        total = sum(1 for line in handle if line.strip())
    return SampleResponse(saved=True, frames=len(payload.frames), total_samples=total)

@app.websocket("/api/v1/sessions/{session_id}/stream")
async def stream(websocket: WebSocket, session_id: str):
    await websocket.accept()
    window: deque[dict] = deque(maxlen=SEQ_LEN)
    candidate_label = None
    stable_count = 0
    emitted_label = None
    await websocket.send_json({
        "type": "ready",
        "session_id": session_id,
        "model_loaded": recognizer.loaded,
        "classes": recognizer.labels,
    })
    if not recognizer.loaded:
        await websocket.send_json({
            "type": "info",
            "message": "نقاط حرکتی دریافت می‌شوند؛ برای تشخیص واژه باید نمونه‌ها جمع‌آوری و مدل آموزش داده شود.",
        })
    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") != "frame":
                continue
            frame = message.get("frame") or {}
            window.append(frame)
            if len(window) < SEQ_LEN or not recognizer.loaded:
                continue
            result = recognizer.predict(resample_frames(list(window)))
            if result is None:
                continue
            label, confidence = result
            await websocket.send_json({
                "type": "prediction",
                "label": label,
                "confidence": confidence,
                "stable": False,
            })
            if confidence >= float(os.getenv("SIGNBRIDGE_CONFIDENCE", "0.80")):
                if label == candidate_label:
                    stable_count += 1
                else:
                    candidate_label, stable_count = label, 1
                if stable_count >= 3 and label != emitted_label:
                    await websocket.send_json({
                        "type": "final",
                        "text": label,
                        "confidence": confidence,
                        "stable": True,
                    })
                    emitted_label = label
            else:
                candidate_label = None
                emitted_label = None
                stable_count = 0
    except WebSocketDisconnect:
        return
