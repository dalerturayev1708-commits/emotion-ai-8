"""Central paths and constants for EMOTION AI 8.

Every other module imports paths from here so the project can be moved
anywhere without editing code. The dataset location can be overridden with
the EMOTION_DATASET_DIR environment variable (EMOTION_ARTIFACTS_DIR and
EMOTION_MODELS_DIR exist too, mainly for isolated testing).
"""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

DATASET_DIR = Path(os.environ.get("EMOTION_DATASET_DIR", PROJECT_ROOT / "dataset")).resolve()
# Images the user rejects in the Dataset Studio are moved here (never deleted).
REJECTED_DIR = Path(os.environ.get("EMOTION_REJECTED_DIR", PROJECT_ROOT / "dataset_rejected")).resolve()

ARTIFACTS_DIR = Path(os.environ.get("EMOTION_ARTIFACTS_DIR", BACKEND_DIR / "artifacts")).resolve()
RUNS_DIR = ARTIFACTS_DIR / "runs"
FACE_CACHE_DIR = ARTIFACTS_DIR / "face_cache"
THUMB_DIR = ARTIFACTS_DIR / "thumbs"
SCAN_CACHE_PATH = ARTIFACTS_DIR / "scan_cache.json"
DATASET_REPORT_PATH = ARTIFACTS_DIR / "dataset_report.json"
SPLITS_PATH = ARTIFACTS_DIR / "splits.json"
SETTINGS_PATH = ARTIFACTS_DIR / "settings.json"

# Trained model files live next to the architecture code (backend/models/).
MODELS_DIR = Path(os.environ.get("EMOTION_MODELS_DIR", BACKEND_DIR / "models")).resolve()
BEST_MODEL_PATH = MODELS_DIR / "best_emotion_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
MODEL_EVALUATION_PATH = MODELS_DIR / "evaluation.json"
FACE_DETECTOR_MODEL_DIR = BACKEND_DIR / "models" / "face_detector"

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

# AI Mood Reactions: phrases.json, gifs/<class>/*.gif, audio/*.wav + manifest.json
REACTIONS_DIR = Path(os.environ.get("EMOTION_REACTIONS_DIR", PROJECT_ROOT / "reactions")).resolve()

# The 8 expression classes. Order defines the model's output index.
CLASSES: list[dict] = [
    {"key": "angry", "en": "Angry", "uz": "Jahldor", "color": "#eb6263"},
    {"key": "neutral", "en": "Neutral", "uz": "Neytral", "color": "#00a888"},
    {"key": "sad", "en": "Sad", "uz": "Xafa", "color": "#338ced"},
    {"key": "happy", "en": "Happy", "uz": "Xursand", "color": "#d28e05"},
    {"key": "sigma", "en": "Sigma", "uz": "Sigma", "color": "#e24d8b"},
    {"key": "disgust", "en": "Disgust", "uz": "Nafrat", "color": "#0aac23"},
    {"key": "fear", "en": "Fear", "uz": "Qo'rquv", "color": "#9887ef"},
    {"key": "surprise", "en": "Surprise", "uz": "Hayrat", "color": "#e76624"},
]
CLASS_KEYS: list[str] = [c["key"] for c in CLASSES]
NUM_CLASSES = len(CLASS_KEYS)

# Formats we can decode reliably (PIL). Everything is re-encoded to JPEG face
# crops before training, so TensorFlow never has to decode these directly.
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Image-like files that we recognise but refuse (reported as "unsupported").
UNSUPPORTED_IMAGE_EXTENSIONS = {".heic", ".heif", ".gif", ".tif", ".tiff", ".avif", ".raw", ".cr2", ".nef", ".dng", ".svg"}

DEFAULT_IMAGE_SIZE = 224


def ensure_dirs() -> None:
    """Create every directory the app writes to (idempotent)."""
    for d in (ARTIFACTS_DIR, RUNS_DIR, FACE_CACHE_DIR, THUMB_DIR, MODELS_DIR, FACE_DETECTOR_MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for key in CLASS_KEYS:
        (DATASET_DIR / key).mkdir(exist_ok=True)
