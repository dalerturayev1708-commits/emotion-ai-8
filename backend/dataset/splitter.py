"""Leakage-aware train / validation / test split.

Rules
-----
* Images are grouped before splitting. A group is
    - all images of one participant (when participant IDs are available), or
    - a single image (when no ID is available),
  and near-duplicate images are merged into the same group (union-find), so a
  near-identical photo can never appear on both sides of the split.
* Groups are assigned greedily to the split that most needs their classes
  (stratification by class counts), in a seeded random order.
* The split is *incremental*: when you add photos later, groups that already
  have a split keep it, and only new groups are assigned. This keeps the test
  set stable across refreshes. Use ``fresh=True`` to re-split from scratch.
"""
from __future__ import annotations

import hashlib
import random
import uuid
from collections import defaultdict
from typing import Any

import numpy as np

from utils.config import CLASS_KEYS, SPLITS_PATH
from utils.io import now_iso, read_json, write_json
from utils.settings import get_settings

from .scanner import usable_images

SPLIT_NAMES = ("train", "validation", "test")


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root: participant groups win over image groups.
            if (ra.startswith("img:"), ra) > (rb.startswith("img:"), rb):
                ra, rb = rb, ra
            self.parent[rb] = ra


def dataset_fingerprint(items: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(items, key=lambda r: r["path"]):
        h.update(f"{r['path']}|{r['label']}|{r.get('sha256')}\n".encode())
    return h.hexdigest()[:16]


def _decide_mode(items: list[dict]) -> str:
    if not items:
        return "image"
    if sum(1 for r in items if r.get("predefined_split")) >= 0.5 * len(items):
        return "predefined"
    with_pid = [r for r in items if r.get("participant")]
    n_participants = len({r["participant"] for r in with_pid})
    return "participant" if n_participants >= 3 and len(with_pid) / len(items) >= 0.5 else "image"


def make_split(report: dict[str, Any], ratios: list[float] | None = None, seed: int | None = None, fresh: bool = False) -> dict[str, Any]:
    settings = get_settings()
    ratios = list(ratios or settings["split_ratios"])
    seed = int(settings["split_seed"] if seed is None else seed)
    total_r = sum(ratios)
    ratios = [r / total_r for r in ratios]

    items = usable_images(report)
    mode = _decide_mode(items)

    # ---- build groups ---------------------------------------------------------------
    uf = _UnionFind()
    by_path = {r["path"]: r for r in items}

    def base_key(r: dict) -> str:
        if mode == "participant" and r.get("participant"):
            return f"pid:{r['participant']}"
        if mode == "predefined" and r.get("predefined_split") in ("validation", "test"):
            # Fixed by the dataset: one group per given split, never moved.
            return f"fixed:{r['predefined_split']}"
        return f"img:{r['sha256']}"

    for r in items:
        uf.find(base_key(r))
    if mode != "predefined":
        # (In predefined mode near-duplicates are not merged: the dataset's own
        # train/test split is authoritative, and on tiny face crops dHash links
        # many unrelated faces.)
        for r in items:
            for other in r.get("near_duplicates", []) or []:
                if other in by_path:
                    uf.union(base_key(r), base_key(by_path[other]))

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in items:
        groups[uf.find(base_key(r))].append(r)
    fixed_assign: dict[str, str] = {}
    if mode == "predefined":
        for g, rs in groups.items():
            if g.startswith("fixed:"):
                fixed_assign[g] = g.split(":", 1)[1]
        has_val = "fixed:validation" in groups
        has_test = "fixed:test" in groups
        # Only the missing evaluation splits are carved out of the train folder
        # (validation 10 %, test 15 % of it).
        val_r = 0.0 if has_val else 0.10
        test_r = 0.0 if has_test else 0.15
        ratios = [1.0 - val_r - test_r, val_r, test_r]

    # ---- previous assignment (incremental mode) ----------------------------------------
    previous = None if fresh else read_json(SPLITS_PATH)
    prev_assign: dict[str, str] = {}
    generation = uuid.uuid4().hex[:8]
    if previous and previous.get("mode") == mode and previous.get("seed") == seed:
        prev_assign = previous.get("group_assignment", {})
        generation = previous.get("generation", generation)

    # Targets are computed over the images that still need a split (in
    # predefined mode the dataset's own val/test folders are not part of the pool).
    pool = [r for g, rs in groups.items() if g not in fixed_assign for r in rs]
    targets = np.array(ratios)[:, None] * np.array(
        [[sum(1 for r in pool if r["label"] == k) for k in CLASS_KEYS]], dtype=float
    )
    counts = np.zeros((3, len(CLASS_KEYS)))
    assignment: dict[str, str] = {}

    def group_vec(rs: list[dict]) -> np.ndarray:
        v = np.zeros(len(CLASS_KEYS))
        for r in rs:
            v[CLASS_KEYS.index(r["label"])] += 1
        return v

    pending = []
    for g, rs in groups.items():
        if g in fixed_assign:
            assignment[g] = fixed_assign[g]
            continue
        # A group keeps its old split if any of its images had one (stable test set).
        old = prev_assign.get(g)
        if old is None:
            olds = {prev_assign.get(f"img:{r['sha256']}") for r in rs} - {None}
            old = olds.pop() if len(olds) == 1 else None
        if old in SPLIT_NAMES:
            assignment[g] = old
            counts[SPLIT_NAMES.index(old)] += group_vec(rs)
        else:
            pending.append(g)

    rng = random.Random(seed)
    rng.shuffle(pending)
    pending.sort(key=lambda g: len(groups[g]), reverse=True)  # big groups first (stable sort keeps shuffle for ties)

    # With few participants the greedy pass could leave validation/test empty, so
    # seed each empty evaluation split with the group closest to its target size.
    if mode == "participant" and len(groups) >= 3:
        for s in (2, 1):
            if ratios[s] > 0 and counts[s].sum() == 0 and len(pending) > 1:
                target = targets[s].sum()
                g = min(pending, key=lambda k: abs(len(groups[k]) - target))
                pending.remove(g)
                assignment[g] = SPLIT_NAMES[s]
                counts[s] += group_vec(groups[g])

    for g in pending:
        vec = group_vec(groups[g])
        need = np.maximum(targets - counts, 0)
        gain = np.minimum(need, vec).sum(axis=1)                 # how much each split needs this group
        fill = counts.sum(axis=1) / np.maximum(targets.sum(axis=1), 1e-9)  # how full each split is
        score = gain - 1e-3 * fill
        if ratios[1] == 0:
            score[1] = -np.inf
        if ratios[2] == 0:
            score[2] = -np.inf
        if gain.max() <= 0:
            score = -fill + np.where(np.array(ratios) > 0, 0, -np.inf)
        s = int(np.argmax(score))
        assignment[g] = SPLIT_NAMES[s]
        counts[s] += vec

    splits: dict[str, list[dict]] = {s: [] for s in SPLIT_NAMES}
    for g, rs in groups.items():
        for r in rs:
            splits[assignment[g]].append({"path": r["path"], "label": r["label"], "sha256": r["sha256"], "participant": r.get("participant")})
    for s in SPLIT_NAMES:
        splits[s].sort(key=lambda r: r["path"])

    per_split = {
        s: {k: sum(1 for r in splits[s] if r["label"] == k) for k in CLASS_KEYS} for s in SPLIT_NAMES
    }
    warnings = []
    for s in ("validation", "test"):
        if ratios[SPLIT_NAMES.index(s)] > 0:
            missing = [k for k in CLASS_KEYS if per_split[s][k] == 0 and any(r["label"] == k for r in items)]
            if missing:
                warnings.append(f"{s} set has no images for: {', '.join(missing)}")
    if mode == "predefined":
        carved = [s for s in ("validation", "test") if f"fixed:{s}" not in fixed_assign]
        if carved:
            warnings.append(
                f"The dataset's own train/test folders are used as given; {' and '.join(carved)} "
                f"{'was' if len(carved) == 1 else 'were'} carved out of the train folder ({', '.join(f'{ratios[SPLIT_NAMES.index(c)]:.0%}' for c in carved)})."
            )
    if mode == "image":
        warnings.append(
            "No participant IDs were found, so the split is per image. Photos of the same person can appear "
            "in train and test, which makes test accuracy look better than it is. Name files like p01_xxx.jpg "
            "or use participant sub-folders."
        )
    participants_by_split = {
        s: sorted({r["participant"] for r in splits[s] if r.get("participant")}) for s in SPLIT_NAMES
    }
    overlap = set(participants_by_split["train"]) & (set(participants_by_split["validation"]) | set(participants_by_split["test"]))
    if mode == "participant" and overlap:
        warnings.append(f"Participants shared between splits (because of near-duplicates): {', '.join(sorted(overlap))}")

    result = {
        "created_at": now_iso(),
        "mode": mode,
        "seed": seed,
        # Same generation = earlier assignments were kept, so a model trained on an
        # older version of this split has never seen the current test images.
        "generation": generation,
        "ratios": [round(r, 4) for r in ratios],
        "fingerprint": dataset_fingerprint(items),
        "n_groups": len(groups),
        "counts": per_split,
        "totals": {s: len(splits[s]) for s in SPLIT_NAMES},
        "participants": participants_by_split,
        "warnings": warnings,
        "group_assignment": assignment,
        "splits": splits,
    }
    write_json(SPLITS_PATH, result, indent=None)
    return result


def load_split() -> dict[str, Any] | None:
    return read_json(SPLITS_PATH)


def ensure_split(report: dict[str, Any]) -> dict[str, Any]:
    """Return a split matching the current dataset (re-computing incrementally if needed)."""
    current = load_split()
    if current and current.get("fingerprint") == dataset_fingerprint(usable_images(report)):
        return current
    return make_split(report)


def split_summary(split: dict[str, Any] | None) -> dict[str, Any] | None:
    if not split:
        return None
    return {k: v for k, v in split.items() if k not in ("splits", "group_assignment")}
