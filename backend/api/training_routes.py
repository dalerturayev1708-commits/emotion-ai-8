"""Training job API."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from dataset.scanner import scanner
from models.architectures import ARCHITECTURES
from training.trainer import DEFAULT_CONFIG, OPTIMIZERS, manager

from .public import public, public_logs

router = APIRouter(prefix="/api/training", tags=["training"])


@router.get("/options")
def options():
    defaults = dict(DEFAULT_CONFIG)
    note = None
    report = scanner.report
    median = (report or {}).get("totals", {}).get("median_width") or 0
    if 0 < median <= 64:
        # Tiny ready-made face crops (e.g. FER-2013, 48x48): 224 px would only
        # upscale them and make CPU training ~5x slower for no gain.
        defaults["image_size"] = 96
        defaults["batch_size"] = 64
        note = "96px input is recommended for this project (much faster on the CPU)."
    return {"architectures": ARCHITECTURES, "defaults": defaults, "optimizers": OPTIMIZERS, "image_sizes": [96, 128, 160, 192, 224], "note": note}


@router.post("/start")
def start(config: dict[str, Any]):
    try:
        st = manager.start(config)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return public({**st, "logs": public_logs(st["logs"])})


@router.post("/stop")
def stop():
    return {"stopping": manager.stop()}


@router.get("/status")
def status(logs_since: int = 0):
    st = manager.status()
    st["logs"] = public_logs(st["logs"])
    total_logs = len(st["logs"])
    st["logs"] = st["logs"][logs_since:] if 0 <= logs_since <= total_logs else st["logs"]
    st["logs_total"] = total_logs
    return public(st)
