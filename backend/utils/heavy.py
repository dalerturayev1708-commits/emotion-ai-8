"""Serialised first import of TensorFlow / Keras / MediaPipe.

At start-up the model loads in one thread while the first face-detection
request (or a dataset scan) creates the MediaPipe detector in another. When
two threads import TensorFlow's module graph at the same time, Python can hand
one of them a half-initialised module ("partially initialized module ...
circular import"), which silently broke model loading. Every code path that
needs these packages calls import_ml() first, so the first import happens
exactly once, in one thread.
"""
from __future__ import annotations

import logging
import threading

_lock = threading.RLock()
_done = False
log = logging.getLogger("emotion.imports")


def import_ml() -> None:
    global _done
    if _done:
        return
    with _lock:
        if _done:
            return
        import tensorflow  # noqa: F401
        import keras  # noqa: F401

        try:
            import mediapipe  # noqa: F401
        except Exception as exc:  # optional - OpenCV fallback exists
            log.info("MediaPipe not importable: %s", exc)
        _done = True
