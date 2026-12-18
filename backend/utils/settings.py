"""Persistent backend settings (stored in artifacts/settings.json)."""
from __future__ import annotations

import re
import threading
from typing import Any

from .config import SETTINGS_PATH
from .io import read_json, write_json

DEFAULT_SETTINGS: dict[str, Any] = {
    # --- dataset scanning ---------------------------------------------------
    # Participant ID taken from the file name, e.g. "p07_happy_003.jpg" -> "p07".
    # A sub-folder inside a class folder (dataset/happy/p07/...) also counts.
    "participant_regex": r"^(p\d+)[_\-\s]",
    "min_image_size": 48,            # px, shorter side; smaller images are excluded
    "min_per_class": 10,             # hard minimum to allow training
    "recommended_per_class": 300,    # target shown in the dashboard
    "blur_threshold": 40.0,          # Laplacian variance below this -> "blurry" warning
    "near_duplicate_distance": 4,    # dHash Hamming distance for near duplicates
    # --- splitting ------------------------------------------------------------
    "split_ratios": [0.70, 0.15, 0.15],
    "split_seed": 42,
    # --- face detection ---------------------------------------------------------
    "face_detector": "auto",         # auto | mediapipe | opencv
    "face_margin": 0.25,             # extra context around the detected face box
    "min_face_confidence": 0.5,
    # --- models ----------------------------------------------------------------
    "auto_promote": True,            # copy the best run of a training job to models/
}

_lock = threading.Lock()
_cache: dict[str, Any] | None = None


def get_settings() -> dict[str, Any]:
    global _cache
    with _lock:
        if _cache is None:
            stored = read_json(SETTINGS_PATH, default={}) or {}
            merged = dict(DEFAULT_SETTINGS)
            merged.update({k: v for k, v in stored.items() if k in DEFAULT_SETTINGS})
            _cache = merged
        return dict(_cache)


def validate_settings(values: dict[str, Any]) -> dict[str, Any]:
    out = get_settings()
    for key, value in values.items():
        if key not in DEFAULT_SETTINGS:
            continue
        default = DEFAULT_SETTINGS[key]
        if key == "participant_regex":
            try:
                re.compile(str(value))
            except re.error as exc:
                raise ValueError(f"participant_regex is not a valid regular expression: {exc}") from exc
            out[key] = str(value)
        elif key == "split_ratios":
            ratios = [float(v) for v in value]
            if len(ratios) != 3 or any(r < 0 for r in ratios) or ratios[0] <= 0:
                raise ValueError("split_ratios must be three non-negative numbers with train > 0")
            total = sum(ratios)
            out[key] = [round(r / total, 4) for r in ratios]
        elif key == "face_detector":
            if value not in ("auto", "mediapipe", "opencv"):
                raise ValueError("face_detector must be auto, mediapipe or opencv")
            out[key] = value
        elif isinstance(default, bool):
            out[key] = bool(value)
        elif isinstance(default, int):
            out[key] = int(value)
        elif isinstance(default, float):
            out[key] = float(value)
        else:
            out[key] = value
    if not 0.0 <= out["face_margin"] <= 1.0:
        raise ValueError("face_margin must be between 0 and 1")
    if not 0.05 <= out["min_face_confidence"] <= 0.99:
        raise ValueError("min_face_confidence must be between 0.05 and 0.99")
    return out


def update_settings(values: dict[str, Any]) -> dict[str, Any]:
    global _cache
    new = validate_settings(values)
    with _lock:
        write_json(SETTINGS_PATH, new)
        _cache = new
    return dict(new)
