"""Training-run registry and the active ("best") model.

    backend/artifacts/runs/<run_id>/   config.json  history.json  model.keras
                                       evaluation.json  summary.json
    backend/models/best_emotion_model.keras   <- promoted run
    backend/models/class_names.json
    backend/models/model_info.json
    backend/models/evaluation.json
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from utils.config import (
    BEST_MODEL_PATH,
    CLASS_KEYS,
    CLASS_NAMES_PATH,
    CLASSES,
    MODEL_EVALUATION_PATH,
    MODEL_INFO_PATH,
    RUNS_DIR,
)
from utils.io import now_iso, read_json, write_json


def run_dir(run_id: str) -> Path:
    path = (RUNS_DIR / run_id).resolve()
    if RUNS_DIR.resolve() not in path.parents:
        raise ValueError("Invalid run id")
    return path


def list_runs(running_run_id: str | None = None) -> list[dict[str, Any]]:
    """All runs, newest first. A run still marked "running" that is not the
    current job's run was interrupted (server stopped or crashed)."""
    if not RUNS_DIR.exists():
        return []
    active = (read_json(MODEL_INFO_PATH) or {}).get("run_id")
    runs = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        summary = read_json(d / "summary.json")
        if not summary:
            continue
        summary["active"] = summary.get("run_id") == active
        if summary.get("status") == "running" and summary.get("run_id") != running_run_id:
            summary["status"] = "interrupted"
        summary["has_model"] = (d / "model.keras").exists()
        runs.append(summary)
    return runs


def get_run(run_id: str) -> dict[str, Any] | None:
    d = run_dir(run_id)
    summary = read_json(d / "summary.json")
    if summary is None:
        return None
    return {
        "summary": summary,
        "config": read_json(d / "config.json"),
        "history": read_json(d / "history.json"),
        "evaluation": read_json(d / "evaluation.json"),
    }


def update_summary(run_id: str, **fields) -> dict[str, Any]:
    d = run_dir(run_id)
    summary = read_json(d / "summary.json") or {"run_id": run_id}
    summary.update(fields)
    write_json(d / "summary.json", summary)
    return summary


def promote_run(run_id: str) -> dict[str, Any]:
    d = run_dir(run_id)
    src = d / "model.keras"
    if not src.exists():
        raise FileNotFoundError(f"Run {run_id} has no saved model")
    summary = read_json(d / "summary.json") or {}
    config = read_json(d / "config.json") or {}
    evaluation = read_json(d / "evaluation.json")

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BEST_MODEL_PATH.with_suffix(".keras.tmp")
    shutil.copy2(src, tmp)
    tmp.replace(BEST_MODEL_PATH)
    write_json(CLASS_NAMES_PATH, CLASS_KEYS)
    info = {
        "run_id": run_id,
        "promoted_at": now_iso(),
        "architecture": summary.get("architecture"),
        "architecture_label": summary.get("architecture_label"),
        "image_size": config.get("image_size", 224),
        "face_crop": config.get("face_crop", True),
        "face_margin": config.get("face_margin", 0.25),
        "live_face_margin": config.get("live_face_margin"),
        "color_mode": config.get("color_mode", "rgb"),
        "trained_classes": config.get("trained_classes") or CLASS_KEYS,
        "temperature": (evaluation or {}).get("temperature", 1.0),
        "classes": CLASSES,
        "params": summary.get("params"),
        "trained_at": summary.get("finished_at"),
        "epochs_trained": summary.get("epochs_trained"),
        "best_val_accuracy": summary.get("best_val_accuracy"),
        "test_accuracy": summary.get("test_accuracy"),
        "test_macro_f1": summary.get("test_macro_f1"),
        "evaluated_on": (evaluation or {}).get("evaluated_on"),
        "dataset": summary.get("dataset"),
    }
    write_json(MODEL_INFO_PATH, info)
    if evaluation:
        write_json(MODEL_EVALUATION_PATH, evaluation)
    elif MODEL_EVALUATION_PATH.exists():
        MODEL_EVALUATION_PATH.unlink()
    return info


def active_model_info() -> dict[str, Any] | None:
    if not BEST_MODEL_PATH.exists():
        return None
    info = read_json(MODEL_INFO_PATH) or {}
    info.setdefault("image_size", 224)
    info.setdefault("temperature", 1.0)
    info["class_names"] = read_json(CLASS_NAMES_PATH) or CLASS_KEYS
    info["file"] = str(BEST_MODEL_PATH)
    info["file_size"] = BEST_MODEL_PATH.stat().st_size
    return info


def active_evaluation() -> dict[str, Any] | None:
    return read_json(MODEL_EVALUATION_PATH) if BEST_MODEL_PATH.exists() else None


def delete_run(run_id: str) -> None:
    info = read_json(MODEL_INFO_PATH) or {}
    if info.get("run_id") == run_id:
        raise ValueError("This run is the active model; promote another run first.")
    shutil.rmtree(run_dir(run_id), ignore_errors=True)
