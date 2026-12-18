"""Face detection with MediaPipe (preferred) and an OpenCV Haar-cascade fallback.

The same detector and the same crop function are used for
  * preparing training images (dataset/preprocess.py) and
  * real-time webcam inference (detection/live.py),
so the model sees identically-framed faces in training and at inference time.

MediaPipe is used through whichever API the installed version provides:
  1. the legacy ``mp.solutions.face_detection`` API, or
  2. the Tasks API (``mediapipe.tasks.python.vision.FaceDetector``), which needs
     the small BlazeFace model file. It is downloaded once to
     backend/models/face_detector/ (or you can place it there manually).
If neither works, OpenCV's bundled Haar cascade is used.
"""
from __future__ import annotations

import logging
import threading
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from utils.config import FACE_DETECTOR_MODEL_DIR
from utils.heavy import import_ml

log = logging.getLogger("emotion.detector")

BLAZE_FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)
BLAZE_FACE_PATH = FACE_DETECTOR_MODEL_DIR / "blaze_face_short_range.tflite"


@dataclass
class Face:
    x: int
    y: int
    w: int
    h: int
    score: float | None

    @property
    def area(self) -> int:
        return self.w * self.h

    def to_dict(self, img_w: int, img_h: int) -> dict:
        """Normalised (0..1) box for the frontend overlay."""
        return {
            "x": self.x / img_w,
            "y": self.y / img_h,
            "w": self.w / img_w,
            "h": self.h / img_h,
            "score": None if self.score is None else round(float(self.score), 4),
        }


def ensure_blazeface_model(download: bool = True) -> bool:
    if BLAZE_FACE_PATH.exists() and BLAZE_FACE_PATH.stat().st_size > 10_000:
        return True
    if not download:
        return False
    try:
        FACE_DETECTOR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = BLAZE_FACE_PATH.with_suffix(".part")
        log.info("Downloading MediaPipe BlazeFace model (~230 KB)...")
        urllib.request.urlretrieve(BLAZE_FACE_URL, tmp)
        tmp.replace(BLAZE_FACE_PATH)
        return True
    except Exception as exc:  # network unavailable, proxy, ...
        log.warning("Could not download the BlazeFace model: %s", exc)
        return False


class _MediaPipeLegacy:
    name = "mediapipe"

    def __init__(self, min_conf: float):
        import_ml()
        import mediapipe as mp

        self._det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=min_conf)

    def detect(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        res = self._det.process(rgb)
        faces: list[Face] = []
        for d in res.detections or []:
            bb = d.location_data.relative_bounding_box
            faces.append(Face(int(bb.xmin * w), int(bb.ymin * h), int(bb.width * w), int(bb.height * h), float(d.score[0])))
        return faces


class _MediaPipeTasks:
    name = "mediapipe"

    def __init__(self, min_conf: float):
        import_ml()
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not ensure_blazeface_model():
            raise RuntimeError("BlazeFace model file is missing")
        self._mp = mp
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(BLAZE_FACE_PATH)),
            min_detection_confidence=min_conf,
        )
        self._det = vision.FaceDetector.create_from_options(options)

    def detect(self, rgb: np.ndarray) -> list[Face]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._det.detect(image)
        faces: list[Face] = []
        for d in res.detections or []:
            bb = d.bounding_box
            score = d.categories[0].score if d.categories else None
            faces.append(Face(int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height), score))
        return faces


class _OpenCVHaar:
    name = "opencv"

    def __init__(self, min_conf: float):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._det = cv2.CascadeClassifier(path)
        if self._det.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        # Haar has no probability; more neighbours = stricter.
        self._neighbors = 4 if min_conf < 0.6 else 6

    def detect(self, rgb: np.ndarray) -> list[Face]:
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        min_side = max(40, int(min(gray.shape[:2]) * 0.12))
        boxes = self._det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=self._neighbors, minSize=(min_side, min_side))
        return [Face(int(x), int(y), int(w), int(h), None) for (x, y, w, h) in boxes]


class FaceDetector:
    """Thread-safe facade. ``backend`` is "auto", "mediapipe" or "opencv"."""

    def __init__(self, backend: str = "auto", min_confidence: float = 0.5, with_fallback: bool = False):
        self._lock = threading.Lock()
        self.requested = backend
        self.min_confidence = min_confidence
        self.impl = self._create(backend, min_confidence)
        self.name = self.impl.name
        self.note: str | None = None
        if backend in ("auto", "mediapipe") and self.name != "mediapipe":
            self.note = "MediaPipe unavailable - using OpenCV Haar cascade"
        # Secondary detector used when the primary finds nothing (dataset prep only).
        self._fallback = None
        if with_fallback and self.name == "mediapipe":
            try:
                self._fallback = _OpenCVHaar(min_confidence)
            except Exception:
                self._fallback = None

    @staticmethod
    def _create(backend: str, min_conf: float):
        if backend in ("auto", "mediapipe"):
            for cls in (_MediaPipeLegacy, _MediaPipeTasks):
                try:
                    return cls(min_conf)
                except Exception as exc:
                    log.info("%s unavailable: %s", cls.__name__, exc)
        return _OpenCVHaar(min_conf)

    def detect(self, rgb: np.ndarray) -> list[Face]:
        with self._lock:
            faces = self.impl.detect(rgb)
            if not faces and self._fallback is not None:
                faces = self._fallback.detect(rgb)
        h, w = rgb.shape[:2]
        clean = []
        for f in faces:
            x, y = max(0, f.x), max(0, f.y)
            x2, y2 = min(w, f.x + f.w), min(h, f.y + f.h)
            if x2 - x >= 8 and y2 - y >= 8:
                clean.append(Face(x, y, x2 - x, y2 - y, f.score))
        return sorted(clean, key=lambda f: f.area, reverse=True)

    def largest_face(self, rgb: np.ndarray) -> tuple[Face | None, int]:
        faces = self.detect(rgb)
        return (faces[0] if faces else None), len(faces)


def square_box(face: Face, img_w: int, img_h: int, margin: float) -> tuple[int, int, int, int]:
    """Expand the face box by ``margin`` and make it square (clipped to the image)."""
    cx, cy = face.x + face.w / 2.0, face.y + face.h / 2.0
    side = max(face.w, face.h) * (1.0 + margin)
    side = min(side, img_w, img_h)
    x1 = int(round(min(max(cx - side / 2.0, 0), img_w - side)))
    y1 = int(round(min(max(cy - side / 2.0, 0), img_h - side)))
    s = int(round(side))
    return x1, y1, s, s


def crop_face(rgb: np.ndarray, face: Face | None, size: int, margin: float) -> np.ndarray:
    """Crop a square face region (or a centre square if no face) and resize to size x size."""
    h, w = rgb.shape[:2]
    if face is not None:
        x, y, s, _ = square_box(face, w, h, margin)
    else:
        s = min(w, h)
        x, y = (w - s) // 2, (h - s) // 2
    crop = rgb[y : y + s, x : x + s]
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


_shared: dict[tuple, FaceDetector] = {}
_shared_lock = threading.Lock()


def get_detector(backend: str, min_confidence: float, with_fallback: bool = False) -> FaceDetector:
    key = (backend, round(min_confidence, 3), with_fallback)
    with _shared_lock:
        if key not in _shared:
            _shared[key] = FaceDetector(backend, min_confidence, with_fallback)
        return _shared[key]
