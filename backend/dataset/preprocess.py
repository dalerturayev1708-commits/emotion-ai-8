"""Turn the user's photographs into model-ready face crops (cached on disk).

Each usable image is loaded (EXIF orientation fixed), its largest face is
detected and cropped with a margin, resized to image_size x image_size and saved
as a JPEG in artifacts/face_cache/. The tf.data pipeline then streams these
small files from disk, so the full dataset is never held in RAM.

If no face is found, the centre square of the photo is used instead and the
image is counted in ``no_face`` so the dashboard can report it honestly.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

import cv2

from detection.face_detector import crop_face, get_detector
from utils.config import DATASET_DIR, FACE_CACHE_DIR
from utils.io import load_rgb, read_json, write_json

log = logging.getLogger("emotion.preprocess")
INDEX_PATH = FACE_CACHE_DIR / "index.json"
_index_lock = threading.Lock()


# Images whose shorter side is at most this many pixels are treated as ready-made face crops.
PRECROPPED_MAX_SIDE = 100
# How tightly such ready-made crops are framed, as a face_margin value. Measured
# with MediaPipe on 573 FER-2013 test images: image side / face box side has a
# median of 1.17. The live camera crop uses this margin for models trained on them.
PRECROPPED_FACE_MARGIN = 0.17


def cache_key(sha256: str, face_crop: bool, size: int, margin: float, detector: str) -> str:
    mode = f"face-{detector}-m{int(round(margin * 100))}" if face_crop else "full"
    return f"{sha256[:24]}_{mode}_{size}"


def prepare_images(
    items: list[dict],
    image_size: int,
    face_crop: bool,
    margin: float,
    detector_backend: str,
    min_confidence: float,
    progress_cb: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Ensure every item has a cached crop. Adds ``cached_path`` to each item."""
    FACE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with _index_lock:
        index: dict = read_json(INDEX_PATH, default={}) or {}
    detector = get_detector(detector_backend, min_confidence, with_fallback=True) if face_crop else None
    det_name = detector.name if detector else "none"
    stats = {"total": len(items), "cached": 0, "processed": 0, "faces_found": 0, "no_face": 0, "precropped": 0, "failed": 0, "detector": det_name}
    failed_items = []
    for i, it in enumerate(items):
        if should_stop and should_stop():
            break
        key = cache_key(it["sha256"], face_crop, image_size, margin, det_name)
        out_path: Path = FACE_CACHE_DIR / f"{key}.jpg"
        meta = index.get(key)
        if out_path.exists() and meta is not None:
            stats["cached"] += 1
        else:
            try:
                rgb = load_rgb(DATASET_DIR / it["path"])
                face = None
                # Tiny images (e.g. FER-2013's 48x48) are already face crops: a
                # detector cannot work on them, so the whole image is used.
                precropped = min(rgb.shape[:2]) <= PRECROPPED_MAX_SIDE
                if detector is not None and not precropped:
                    face, _ = detector.largest_face(rgb)
                crop = crop_face(rgb, face, image_size, margin)
                cv2.imwrite(str(out_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                meta = {"face": face is not None if face_crop else None, "precropped": precropped}
                index[key] = meta
                stats["processed"] += 1
            except Exception as exc:
                log.warning("Failed to prepare %s: %s", it["path"], exc)
                stats["failed"] += 1
                failed_items.append(it["path"])
                continue
        it["cached_path"] = str(out_path)
        if face_crop and meta.get("precropped"):
            stats["precropped"] += 1
        elif face_crop:
            if meta.get("face"):
                stats["faces_found"] += 1
            else:
                stats["no_face"] += 1
                it["no_face"] = True
        if progress_cb and (i % 10 == 0 or i == len(items) - 1):
            progress_cb(i + 1, len(items))
        if stats["processed"] and stats["processed"] % 200 == 0:
            with _index_lock:
                write_json(INDEX_PATH, index, indent=None)
    with _index_lock:
        write_json(INDEX_PATH, index, indent=None)
    stats["failed_items"] = failed_items[:50]
    return stats
