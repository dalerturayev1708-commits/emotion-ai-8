"""Step 1 (project .venv): pack the app's own split into one small .npz for GPU training.

Uses exactly the cached 96px face crops the app evaluates on, averaged 2x2 to
48px - the same operation the exported model applies to live camera crops.

    .venv\\Scripts\\python backend\\training_gpu\\prepare_data.py D:\\emotion-gpu\\fer48.npz
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.preprocess import cache_key  # noqa: E402
from utils.config import ARTIFACTS_DIR, CLASS_KEYS, FACE_CACHE_DIR  # noqa: E402
from utils.io import read_json  # noqa: E402

SIZE = 96


def load(item: dict) -> np.ndarray:
    path = FACE_CACHE_DIR / f"{cache_key(item['sha256'], True, SIZE, 0.25, 'mediapipe')}.jpg"
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (SIZE, SIZE):
        raise FileNotFoundError(f"No 96px face crop for {item['path']} - run one 96px training in the app first.")
    return cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)


def main(out: str) -> None:
    split = read_json(ARTIFACTS_DIR / "splits.json")
    arrays = {"fingerprint": np.array(split["fingerprint"])}
    for name in ("train", "validation"):  # the test set is deliberately NOT exported
        items = split["splits"][name]
        with ThreadPoolExecutor(8) as pool:
            arrays[f"x_{name}"] = np.stack(list(pool.map(load, items)))
        arrays[f"y_{name}"] = np.array([CLASS_KEYS.index(r["label"]) for r in items], dtype=np.int64)
        print(name, arrays[f"x_{name}"].shape, np.bincount(arrays[f"y_{name}"], minlength=len(CLASS_KEYS)))
    np.savez(out, **arrays)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
