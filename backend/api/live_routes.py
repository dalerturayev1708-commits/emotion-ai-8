"""WebSocket for real-time inference.

Protocol
  client -> server  binary   one JPEG-encoded webcam frame
  client -> server  text     {"type": "config", "smoothing": 0.6}
  server -> client  text     {"type": "hello", ...} once, then one
                             {"type": "result", ...} per received frame
The browser sends the next frame only after it receives the previous result,
so the server is never flooded and latency stays low on a CPU.
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from detection.live import LiveSession
from detection.predictor import predictor
from utils.config import CLASSES

router = APIRouter(tags=["live"])
log = logging.getLogger("emotion.live")


@router.websocket("/ws/live")
async def live(ws: WebSocket):
    await ws.accept()
    try:
        session = await asyncio.to_thread(LiveSession)
    except Exception as exc:
        await ws.send_json({"type": "error", "error": f"Face detector failed to start: {exc}"})
        await ws.close()
        return
    await ws.send_json(
        {
            "type": "hello",
            "model_loaded": predictor.loaded,
            "model": predictor.info,
            "classes": CLASSES,
            "detector": session.detector.name,
            "detector_note": session.detector.note,
            "image_size": predictor.image_size,
            "temperature": predictor.temperature,
        }
    )
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                result = await asyncio.to_thread(session.process, msg["bytes"])
                await ws.send_json(result)
            elif msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                if data.get("type") == "config":
                    session.configure(data)
                    await ws.send_json({"type": "config_ok", "smoothing": session.smoothing})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # keep the server alive on any per-client failure
        log.warning("Live session ended with error: %s", exc)
