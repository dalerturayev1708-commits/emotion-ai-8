"""Per-connection real-time inference: decode -> detect -> crop -> CNN -> smooth.

Frames arrive from the browser over a WebSocket as JPEG bytes. Nothing is
written to disk: each frame lives only in memory for the few milliseconds it
takes to analyse it.

Smoothing is an exponential moving average over probability vectors
    s_t = a * s_{t-1} + (1 - a) * p_t
A convex combination of probability distributions is itself a distribution,
so smoothed percentages still sum to 100% - nothing is inflated or forced.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from utils.config import CLASS_KEYS
from utils.settings import get_settings

from .face_detector import crop_face, get_detector
from .predictor import predictor

MAX_FRAME_SIDE = 960
RESET_AFTER_MISSES = 6


class LiveSession:
    def __init__(self) -> None:
        s = get_settings()
        self.detector = get_detector(s["face_detector"], s["min_face_confidence"])
        self.margin = float(s["face_margin"])
        self.smoothing = 0.6
        self.smoothed: np.ndarray | None = None
        self.misses = 0
        self.frames = 0

    def configure(self, cfg: dict) -> None:
        if "smoothing" in cfg:
            self.smoothing = float(min(max(cfg["smoothing"], 0.0), 0.95))
            if self.smoothing == 0:
                self.smoothed = None

    def process(self, jpeg: bytes) -> dict:
        t0 = time.perf_counter()
        buf = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"type": "error", "error": "Could not decode frame"}
        h, w = bgr.shape[:2]
        if max(h, w) > MAX_FRAME_SIDE:
            scale = MAX_FRAME_SIDE / max(h, w)
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()

        faces = self.detector.detect(rgb)
        t2 = time.perf_counter()
        self.frames += 1
        result: dict = {
            "type": "result",
            "frame": self.frames,
            "model_loaded": predictor.loaded,
            "detector": self.detector.name,
            "faces": len(faces),
            "face": None,
            "probs": None,
            "raw_probs": None,
            "top": None,
        }
        if not faces:
            self.misses += 1
            if self.misses >= RESET_AFTER_MISSES:
                self.smoothed = None
            result["status"] = "no_face"
            result["timing_ms"] = {"decode": round((t1 - t0) * 1000, 1), "detect": round((t2 - t1) * 1000, 1), "infer": 0.0, "total": round((t2 - t0) * 1000, 1)}
            return result

        self.misses = 0
        face = faces[0]
        result["face"] = face.to_dict(w, h)
        result["status"] = "face"
        infer_ms = 0.0
        if predictor.loaded:
            # Use the framing the training images had (e.g. tighter for FER-2013 crops).
            margin = predictor.live_face_margin if predictor.live_face_margin is not None else self.margin
            crop = crop_face(rgb, face, predictor.image_size, margin)
            t3 = time.perf_counter()
            probs = predictor.predict(crop)
            infer_ms = (time.perf_counter() - t3) * 1000
            if probs is not None:
                a = self.smoothing
                self.smoothed = probs if (self.smoothed is None or a == 0) else a * self.smoothed + (1 - a) * probs
                sm = self.smoothed / self.smoothed.sum()
                order = np.argsort(-sm)
                top, second = int(order[0]), int(order[1])
                result.update(
                    probs=[round(float(v), 5) for v in sm],
                    raw_probs=[round(float(v), 5) for v in probs],
                    top={"key": CLASS_KEYS[top], "index": top, "prob": round(float(sm[top]), 5)},
                    margin=round(float(sm[top] - sm[second]), 5),
                    status="prediction",
                )
        else:
            result["status"] = "no_model"
        result["timing_ms"] = {
            "decode": round((t1 - t0) * 1000, 1),
            "detect": round((t2 - t1) * 1000, 1),
            "infer": round(infer_ms, 1),
            "total": round((time.perf_counter() - t0) * 1000, 1),
        }
        return result
