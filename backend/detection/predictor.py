"""Loads the active model and turns a face crop into 8 calibrated probabilities."""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from models.registry import active_model_info
from utils.config import BEST_MODEL_PATH, CLASS_KEYS
from utils.heavy import import_ml

log = logging.getLogger("emotion.predictor")


class EmotionPredictor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self._fn = None
        self.info: dict | None = None
        self.class_names: list[str] = list(CLASS_KEYS)
        self.temperature = 1.0
        self.image_size = 224
        self.color_mode = "rgb"
        self.live_face_margin: float | None = None
        self._mask: np.ndarray | None = None
        self.error: str | None = None
        self.loading = False
        self.tf_version: str | None = None

    @property
    def loaded(self) -> bool:
        return self._fn is not None

    def load(self) -> bool:
        """(Re)load models/best_emotion_model.keras. Safe to call when it is missing."""
        self.loading = True
        try:
            import_ml()
            import keras
            import tensorflow as tf

            self.tf_version = tf.__version__
            info = active_model_info()
            if info is None:
                with self._lock:
                    self.model, self._fn, self.info = None, None, None
                self.error = None
                log.info("No trained model found at %s - live view will run face detection only.", BEST_MODEL_PATH)
                return False
            t0 = time.time()
            model = keras.models.load_model(BEST_MODEL_PATH, compile=False)
            try:
                core = keras.Model(model.inputs, model.get_layer("logits").output)
                use_logits = True
            except ValueError:
                core, use_logits = model, False
            size = int(model.input_shape[1] or info.get("image_size", 224))

            @tf.function(input_signature=[tf.TensorSpec([None, size, size, 3], tf.float32)], reduce_retracing=True)
            def fn(x):
                return core(x, training=False)

            fn(tf.zeros([2, size, size, 3], tf.float32))  # warm-up / trace once
            with self._lock:
                self.model, self._fn, self.info = model, fn, info
                self._use_logits = use_logits
                self.class_names = list(info.get("class_names") or CLASS_KEYS)
                self.temperature = float(info.get("temperature") or 1.0)
                self.image_size = size
                self.color_mode = info.get("color_mode") or "rgb"
                self.live_face_margin = info.get("live_face_margin")
                trained = set(info.get("trained_classes") or CLASS_KEYS)
                # Classes the model never saw (no images) can never be predicted.
                self._mask = np.array([0.0 if k in trained else -np.inf for k in CLASS_KEYS])
            self.error = None
            log.info("Loaded %s (%s) in %.1fs, T=%.3f", BEST_MODEL_PATH.name, info.get("architecture"), time.time() - t0, self.temperature)
            return True
        except Exception as exc:
            log.exception("Failed to load model")
            self.error = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.model, self._fn = None, None
            return False
        finally:
            self.loading = False

    def reload(self) -> bool:
        return self.load()

    def predict(self, face_rgb: np.ndarray) -> np.ndarray | None:
        """face_rgb: (size, size, 3) uint8 -> calibrated probability vector (sums to 1)."""
        with self._lock:
            fn = self._fn
            if fn is None:
                return None
            if self.color_mode == "grayscale":
                # Model was trained on grayscale photos: feed it grayscale too.
                g = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
                face_rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            mask = self._mask
            # Batch of 2 identical crops: TensorFlow 2.2x's oneDNN kernels are
            # ~50x slower for batch size 1 on some CPUs (1.5 s vs 28 ms measured).
            x = np.repeat(face_rgb.astype(np.float32)[None, ...], 2, axis=0)
            out = fn(x).numpy()[0].astype(np.float64)
            t = self.temperature
            use_logits = self._use_logits
        logits = out if use_logits else np.log(np.clip(out, 1e-7, 1.0))
        z = logits / max(t, 1e-3) + (mask if mask is not None and mask.shape == logits.shape else 0.0)
        z -= z.max()
        p = np.exp(z)
        return p / p.sum()

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "loading": self.loading,
            "error": self.error,
            "image_size": self.image_size,
            "temperature": self.temperature,
            "class_names": self.class_names,
            "info": self.info,
            "tf_version": self.tf_version,
        }


predictor = EmotionPredictor()
