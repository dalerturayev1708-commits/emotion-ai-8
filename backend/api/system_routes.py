"""Health, overview and settings."""
from __future__ import annotations

import platform

from fastapi import APIRouter, HTTPException

from detection.face_detector import get_detector
from detection.predictor import predictor
from models.registry import active_evaluation, active_model_info, list_runs
from training.trainer import manager
from utils.config import CLASSES
from utils.settings import DEFAULT_SETTINGS, get_settings, update_settings

from .public import public

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    s = get_settings()
    try:
        det = get_detector(s["face_detector"], s["min_face_confidence"])
        detector = {"name": det.name, "note": det.note}
    except Exception as exc:
        detector = {"name": None, "note": str(exc)}
    return {
        "status": "ok",
        "python": platform.python_version(),
        "tensorflow": predictor.tf_version,
        "model_loaded": predictor.loaded,
        "model_loading": predictor.loading,
        "model_error": predictor.error,
        "detector": detector,
    }


@router.get("/classes")
def classes():
    return CLASSES


@router.get("/overview")
def overview():
    st = manager.status()
    cur = st.get("current") or {}
    runs = list_runs(cur.get("run_id") if st["state"] == "running" else None)
    return public({
        "model": active_model_info(),
        "predictor": {"loaded": predictor.loaded, "loading": predictor.loading, "error": predictor.error},
        "evaluation": active_evaluation(),
        "training": {k: st[k] for k in ("state", "phase", "message", "progress", "current", "started_at", "finished_at")},
        "runs": runs[:10],
        "runs_total": len(runs),
    })


@router.get("/settings")
def read_settings():
    return {"settings": get_settings(), "defaults": DEFAULT_SETTINGS}


@router.put("/settings")
def write_settings(values: dict):
    try:
        return {"settings": update_settings(values), "defaults": DEFAULT_SETTINGS}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
