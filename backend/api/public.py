"""What the website may see.

The dataset (photos, file names, image counts, split details) is private: it is
used on this computer for training only and is never sent to the browser. Every
endpoint that returns stored run/model/training data passes it through here. The
full files stay on disk in backend/artifacts/runs/.
"""
from __future__ import annotations

import re
from typing import Any

PRIVATE_KEYS = frozenset(
    {
        "dataset", "dataset_dir", "split", "preprocessing", "members",
        "mistakes", "support", "confusion_matrix", "classification_report",
        "n", "n_eval", "no_face_in_eval",
    }
)


def public(obj: Any) -> Any:
    """Copy of ``obj`` without any dataset information."""
    if isinstance(obj, dict):
        return {k: public(v) for k, v in obj.items() if k not in PRIVATE_KEYS}
    if isinstance(obj, (list, tuple)):
        return [public(v) for v in obj]
    return obj


def public_logs(logs: list[dict]) -> list[dict]:
    """Training log without the lines that describe the dataset (errors are kept)."""
    out = []
    for entry in logs:
        if entry.get("private") and entry["level"] != "error":
            continue
        msg = re.sub(r" on [\d,]+ (held-out test )?images", " on the test set", entry["msg"])
        out.append({"t": entry["t"], "level": entry["level"], "msg": msg})
    return out
