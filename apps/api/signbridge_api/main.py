from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import ClipPredictionPayload, SamplePayload, SampleResponse
from .features import resample_frames, SEQ_LEN
from .model import SignModel

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data"
SAMPLES_FILE = DATA_DIR / "samples.jsonl"
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SignBridge API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
recognizer = SignModel()


def read_sample_rows():
    if not SAMPLES_FILE.exists():
        return []
    rows = []
    with SAMPLES_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                if line.strip():
                    rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "signbridge-api",
        "model_loaded": recognizer.loaded,
    }


@app.get("/api/v1/model/status")
def model_status():
    return {
        "loaded": recognizer.loaded,
        "classes": recognizer.labels,
        "class_count": len(recognizer.labels),
        "metadata": recognizer.metadata,
        "confidence_threshold": float(os.getenv("SIGNBRIDGE_CONFIDENCE", "0.85")),
        "error": recognizer.error,
        "checkpoint": str(recognizer.path),
    }


@app.get("/api/v1/samples/stats")
def sample_stats():
    rows = read_sample_rows()
    by_label = Counter(str(row.get("label", "unknown")) for row in rows)
    by_signer = Counter(str(row.get("signer_id", "unknown")) for row in rows)
    return {
        "total": len(rows),
        "by_label": dict(sorted(by_label.items())),
        "by_signer": dict(sorted(by_signer.items())),
        "target_per_label": 15,
    }


@app.post("/api/v1/samples", response_model=SampleResponse)
def save_sample(payload: SamplePayload):
    if not payload.consent:
        raise HTTPException(status_code=400, detail="ذخیره نمونه بدون رضایت مجاز نیست.")

    hand_frames = sum(1 for frame in payload.frames if frame.left_hand or frame.right_hand)
    required_hand_frames = max(6, int(len(payload.frames) * 0.6))
    if hand_frames < required_hand_frames:
        raise HTTPException(
            status_code=400,
            detail=f"در {hand_frames} فریم از {len(payload.frames)} فریم دست تشخیص داده شده؛ دست باید در حداقل ۶۰٪ فریم‌ها دیده شود.",
        )

    duration_ms = payload.frames[-1].timestamp - payload.frames[0].timestamp
    if duration_ms < 500:
        raise HTTPException(status_code=400, detail="مدت نمونه خیلی کوتاه است؛ حداقل ۱ ثانیه ضبط کنید.")

    record = {
        "sample_id": str(uuid4()),
        "label": payload.label,
        "signer_id": payload.signer_id,
        "consent": True,
        "created_at": int(time.time()),
        "duration_ms": duration_ms,
        "hand_frames": hand_frames,
        "frames": [frame.model_dump() for frame in payload.frames],
    }
    with SAMPLES_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    total = len(read_sample_rows())
    return SampleResponse(
        saved=True,
        frames=len(payload.frames),
        hand_frames=hand_frames,
        total_samples=total,
        label=payload.label,
        signer_id=payload.signer_id,
    )




@app.post("/api/v1/predict/clip")
def predict_clip(payload: ClipPredictionPayload):
    """Classify one complete isolated sign clip, matching the training setup."""
    if not recognizer.loaded:
        raise HTTPException(status_code=503, detail="مدل آموزش‌دیده بارگذاری نشده است.")

    frames = [frame.model_dump() for frame in payload.frames]
    hand_frames = sum(1 for frame in frames if frame.get("left_hand") or frame.get("right_hand"))
    if hand_frames < max(6, int(len(frames) * 0.5)):
        raise HTTPException(
            status_code=422,
            detail=f"دست فقط در {hand_frames} فریم از {len(frames)} فریم دیده شده است. کل حرکت را در محدوده دوربین اجرا کن.",
        )

    duration_ms = frames[-1]["timestamp"] - frames[0]["timestamp"]
    if duration_ms < 600:
        raise HTTPException(status_code=422, detail="ویدئوی علامت خیلی کوتاه است؛ حرکت را کامل و با مکث کوتاه ضبط کن.")

    try:
        result = recognizer.predict_details(resample_frames(frames), top_k=5)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"خطا در تحلیل حرکت: {exc}") from exc
    if result is None:
        raise HTTPException(status_code=503, detail=recognizer.error or "مدل آماده پیش‌بینی نیست.")

    topk = result["topk"]
    confidence = float(result["confidence"])
    second_confidence = float(topk[1]["confidence"]) if len(topk) > 1 else 0.0
    min_confidence = float(os.getenv("SIGNBRIDGE_CLIP_CONFIDENCE", "0.50"))
    min_margin = float(os.getenv("SIGNBRIDGE_CLIP_MARGIN", "0.08"))
    accepted = confidence >= min_confidence and (confidence - second_confidence) >= min_margin

    return {
        "label": result["label"],
        "confidence": confidence,
        "topk": topk,
        "accepted": accepted,
        "frames": len(frames),
        "hand_frames": hand_frames,
        "duration_ms": duration_ms,
        "note": "امتیاز مدل احتمال کالیبره‌شده یا تضمین ترجمه صحیح نیست.",
    }


@app.websocket("/api/v1/sessions/{session_id}/stream")
async def stream(websocket: WebSocket, session_id: str):
    await websocket.accept()
    window: deque[dict] = deque(maxlen=SEQ_LEN)

    candidate_label = None
    stable_count = 0
    emitted_label = None
    low_confidence_count = 0
    no_hand_count = 0
    no_hand_notice_sent = False

    threshold = float(os.getenv("SIGNBRIDGE_CONFIDENCE", "0.85"))
    release_threshold = float(os.getenv("SIGNBRIDGE_RELEASE_CONFIDENCE", "0.55"))
    required_stable_frames = int(os.getenv("SIGNBRIDGE_STABLE_FRAMES", "5"))
    required_release_frames = int(os.getenv("SIGNBRIDGE_RELEASE_FRAMES", "8"))

    await websocket.send_json({
        "type": "ready",
        "session_id": session_id,
        "model_loaded": recognizer.loaded,
        "classes": recognizer.labels,
        "confidence_threshold": threshold,
    })
    if not recognizer.loaded:
        await websocket.send_json({
            "type": "info",
            "message": "مدل آموزش‌دیده بارگذاری نشده است؛ وضعیت API و مسیر فایل مدل را بررسی کنید.",
        })

    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") != "frame":
                continue

            frame = message.get("frame") or {}
            has_hand = bool(frame.get("left_hand") or frame.get("right_hand"))

            if not has_hand:
                no_hand_count += 1
                if not no_hand_notice_sent:
                    await websocket.send_json({
                        "type": "prediction",
                        "label": "دست را مقابل دوربین قرار دهید",
                        "confidence": 0.0,
                        "accepted": False,
                        "stable": False,
                    })
                    no_hand_notice_sent = True

                if no_hand_count >= 5:
                    window.clear()
                    candidate_label = None
                    stable_count = 0
                    emitted_label = None
                    low_confidence_count = 0
                continue

            no_hand_count = 0
            no_hand_notice_sent = False

            if not recognizer.loaded:
                continue

            window.append(frame)
            if len(window) < SEQ_LEN:
                continue

            result = recognizer.predict_details(resample_frames(list(window)), top_k=5)
            if result is None:
                continue

            label = result["label"]
            confidence = result["confidence"]
            accepted = confidence >= threshold

            await websocket.send_json({
                "type": "prediction",
                "label": label,
                "confidence": confidence,
                "accepted": accepted,
                "stable": False,
                "topk": result["topk"],
            })

            if confidence < release_threshold:
                low_confidence_count += 1
            else:
                low_confidence_count = 0

            # A sustained low-confidence interval indicates the signer has
            # left the previous sign; a brief confidence wobble does not.
            if low_confidence_count >= required_release_frames:
                emitted_label = None
                candidate_label = None
                stable_count = 0
                low_confidence_count = 0

            if not accepted:
                candidate_label = None
                stable_count = 0
                continue

            if label == candidate_label:
                stable_count += 1
            else:
                candidate_label = label
                stable_count = 1

            if stable_count >= required_stable_frames and label != emitted_label:
                await websocket.send_json({
                    "type": "final",
                    "text": label,
                    "confidence": confidence,
                    "stable": True,
                })
                emitted_label = label

    except WebSocketDisconnect:
        return
