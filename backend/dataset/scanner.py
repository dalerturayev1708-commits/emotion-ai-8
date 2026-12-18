"""Dataset scanner: discovers, validates and audits the user's own photographs.

Layout A (flat class folders, optional participant sub-folders):

    dataset/
        angry/      p01_angry_001.jpg  p02_angry_001.jpg ...
        neutral/    p01/IMG_0001.jpg   (sub-folder name = participant ID)
        ...

Layout B (a dataset that comes with its own split, e.g. FER-2013):

    dataset/
        train/<class>/...    test/<class>/...    (optional val/ or validation/)

Layout-B images keep their given split; validation is carved out of train
when there is no val/ folder.

For each image we record: size, SHA-256 (exact duplicates), a 64-bit dHash
(near duplicates), sharpness (Laplacian variance), brightness and the
participant ID. Results are cached by (path, size, mtime) so a refresh only
analyses new or changed files - adding more photos later is cheap.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from utils.config import (
    CLASS_KEYS,
    CLASSES,
    DATASET_DIR,
    DATASET_REPORT_PATH,
    SCAN_CACHE_PATH,
    SUPPORTED_EXTENSIONS,
    UNSUPPORTED_IMAGE_EXTENSIONS,
)
from utils.io import now_iso, read_json, write_json
from utils.settings import get_settings

log = logging.getLogger("emotion.scanner")

# Issue codes. "error" issues exclude the image from training.
ISSUES = {
    "corrupted": ("error", "File cannot be decoded as an image"),
    "unsupported_format": ("error", "Unsupported format (convert to JPG/PNG)"),
    "too_small": ("error", "Image is smaller than the minimum size"),
    "duplicate": ("error", "Exact duplicate of another image (extra copy excluded)"),
    "label_conflict": ("error", "Same image appears in different class folders"),
    "near_duplicate": ("warning", "Visually almost identical to another image"),
    "blurry": ("warning", "Image looks blurry"),
    "too_dark": ("warning", "Image is very dark"),
    "too_bright": ("warning", "Image is very bright / over-exposed"),
    "grayscale": ("info", "Image is grayscale (converted to RGB)"),
}

CACHE_VERSION = 2

# Top-level folders meaning "this dataset already comes with a split" (e.g. FER-2013).
SPLIT_FOLDERS = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}


# ----------------------------------------------------------------------------------
# Per-image analysis
# ----------------------------------------------------------------------------------
def _dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def analyze_image(path: Path) -> dict[str, Any]:
    """Decode one file and compute its fingerprints and quality metrics."""
    from PIL import Image, ImageOps

    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(path) as probe:
            probe.verify()  # structural check (truncated / corrupt files)
        with Image.open(path) as img:
            fmt = (img.format or "").upper()
            mode = img.mode
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        return {"ok": False, "sha256": sha, "error": f"{type(exc).__name__}: {exc}"[:200]}

    h, w = rgb.shape[:2]
    scale = 512.0 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    is_gray = mode in ("L", "LA", "1", "I", "I;16") or bool(
        np.abs(small[..., 0].astype(int) - small[..., 1]).mean() < 1.5
        and np.abs(small[..., 1].astype(int) - small[..., 2]).mean() < 1.5
    )
    return {
        "ok": True,
        "sha256": sha,
        "width": int(w),
        "height": int(h),
        "format": fmt,
        "dhash": f"{_dhash(gray):016x}",
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "brightness": round(float(gray.mean()), 2),
        "grayscale": is_gray,
    }


# ----------------------------------------------------------------------------------
# Scanner with progress + cache
# ----------------------------------------------------------------------------------
class DatasetScanner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.progress: dict[str, Any] = {"scanning": False, "done": 0, "total": 0, "started_at": None}
        self._report: dict[str, Any] | None = read_json(DATASET_REPORT_PATH)

    # -- public API ----------------------------------------------------------------
    @property
    def report(self) -> dict[str, Any] | None:
        return self._report

    def is_scanning(self) -> bool:
        return bool(self.progress.get("scanning"))

    def start_scan(self) -> bool:
        """Start a background rescan. Returns False if one is already running."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return False
            self._thread = threading.Thread(target=self._scan_safe, name="dataset-scan", daemon=True)
            self.progress = {"scanning": True, "done": 0, "total": 0, "started_at": now_iso(), "error": None}
            self._thread.start()
            return True

    def scan_blocking(self, progress_cb: Callable[[int, int], None] | None = None) -> dict[str, Any]:
        """Synchronous scan (used by the training job and the CLI)."""
        if self._thread and self._thread.is_alive():
            self._thread.join()
        with self._lock:
            self.progress = {"scanning": True, "done": 0, "total": 0, "started_at": now_iso(), "error": None}
        try:
            return self._scan(progress_cb)
        finally:
            self.progress["scanning"] = False

    def ensure_report(self) -> dict[str, Any]:
        return self._report or self.scan_blocking()

    # -- internals -----------------------------------------------------------------
    def _scan_safe(self) -> None:
        try:
            self._scan()
        except Exception as exc:  # pragma: no cover - surfaced to the UI
            log.exception("Dataset scan failed")
            self.progress["error"] = str(exc)
        finally:
            self.progress["scanning"] = False

    def _discover(self, participant_re: re.Pattern) -> tuple[list[dict], list[str], list[str]]:
        files: list[dict] = []
        unknown_folders: list[str] = []
        if not DATASET_DIR.exists():
            return files, unknown_folders, list(CLASS_KEYS)
        present = {p.name.lower(): p for p in DATASET_DIR.iterdir() if p.is_dir()}
        # (folder that contains class folders, predefined split or None)
        roots: list[tuple[Path, str | None]] = [(DATASET_DIR, None)]
        for name, split in SPLIT_FOLDERS.items():
            if name in present:
                roots.append((present[name], split))
        for name in present:
            if name not in CLASS_KEYS and name not in SPLIT_FOLDERS and not name.startswith((".", "_")):
                unknown_folders.append(name)
        found: set[str] = set()
        for base, split in roots:
            sub = {p.name.lower(): p for p in base.iterdir() if p.is_dir()}
            if split is not None:
                unknown_folders += [f"{base.name}/{n}" for n in sub if n not in CLASS_KEYS and not n.startswith((".", "_"))]
            for label in CLASS_KEYS:
                if label in sub and self._walk_class(sub[label], label, split, participant_re, files):
                    found.add(label)
        missing = [k for k in CLASS_KEYS if k not in found]
        return files, unknown_folders, missing

    @staticmethod
    def _walk_class(folder: Path, label: str, split: str | None, participant_re: re.Pattern, files: list[dict]) -> int:
        n = 0
        for root, dirs, names in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
            rel_root = Path(root).relative_to(folder)
            sub_participant = rel_root.parts[0] if rel_root.parts else None
            for fname in sorted(names):
                if fname.startswith(".") or fname.lower() in ("thumbs.db", "desktop.ini"):
                    continue
                full = Path(root) / fname
                participant = sub_participant
                if participant is None:
                    m = participant_re.search(fname)
                    participant = m.group(1) if m and m.groups() else (m.group(0) if m else None)
                files.append(
                    {
                        "path": full.relative_to(DATASET_DIR).as_posix(),
                        "label": label,
                        "ext": full.suffix.lower(),
                        "participant": participant.lower() if participant else None,
                        "predefined_split": split,
                    }
                )
                n += 1
        return n

    def _scan(self, progress_cb: Callable[[int, int], None] | None = None) -> dict[str, Any]:
        t0 = time.time()
        settings = get_settings()
        participant_re = re.compile(settings["participant_regex"], re.IGNORECASE)
        files, unknown_folders, missing = self._discover(participant_re)
        cache = read_json(SCAN_CACHE_PATH, default={}) or {}
        if cache.get("version") != CACHE_VERSION:
            cache = {"version": CACHE_VERSION, "entries": {}}
        entries: dict[str, dict] = cache["entries"]
        new_entries: dict[str, dict] = {}

        images = [f for f in files if f["ext"] in SUPPORTED_EXTENSIONS]
        self.progress["total"] = len(images)
        ignored_files = 0
        records: list[dict] = []
        done = 0
        for f in files:
            ext = f["ext"]
            if ext not in SUPPORTED_EXTENSIONS:
                if ext in UNSUPPORTED_IMAGE_EXTENSIONS:
                    records.append({**f, "status": "excluded", "issues": ["unsupported_format"]})
                else:
                    ignored_files += 1
                continue
            full = DATASET_DIR / f["path"]
            try:
                st = full.stat()
            except OSError:
                continue
            key = f"{f['path']}|{st.st_size}|{st.st_mtime_ns}"
            info = entries.get(key)
            if info is None:
                try:
                    info = analyze_image(full)
                except OSError as exc:
                    info = {"ok": False, "sha256": None, "error": str(exc)}
            new_entries[key] = info
            rec = {**f, "bytes": st.st_size, **{k: v for k, v in info.items() if k != "ok"}}
            rec["issues"] = [] if info.get("ok") else ["corrupted"]
            records.append(rec)
            done += 1
            if done % 25 == 0 or done == len(images):
                self.progress["done"] = done
                if progress_cb:
                    progress_cb(done, len(images))
                if done % 500 == 0:  # persist partial progress for very large datasets
                    write_json(SCAN_CACHE_PATH, {"version": CACHE_VERSION, "entries": {**entries, **new_entries}}, indent=None)

        write_json(SCAN_CACHE_PATH, {"version": CACHE_VERSION, "entries": new_entries}, indent=None)
        self._apply_quality_rules(records, settings)
        report = self._build_report(records, settings, unknown_folders, missing, ignored_files, time.time() - t0)
        write_json(DATASET_REPORT_PATH, report, indent=None)
        self._report = report
        self.progress["done"] = len(images)
        return report

    @staticmethod
    def _apply_quality_rules(records: list[dict], settings: dict) -> None:
        min_size = settings["min_image_size"]
        blur_t = settings["blur_threshold"]
        decoded = [r for r in records if "width" in r]
        for r in decoded:
            if min(r["width"], r["height"]) < min_size:
                r["issues"].append("too_small")
            if r["sharpness"] < blur_t:
                r["issues"].append("blurry")
            if r["brightness"] < 35:
                r["issues"].append("too_dark")
            elif r["brightness"] > 225:
                r["issues"].append("too_bright")
            if r.get("grayscale"):
                r["issues"].append("grayscale")

        # Exact duplicates (same bytes). Keep the first copy within a class; if the
        # same photo sits in two different class folders the label is ambiguous,
        # so every copy is excluded.
        by_sha: dict[str, list[dict]] = defaultdict(list)
        for r in decoded:
            by_sha[r["sha256"]].append(r)
        for group in by_sha.values():
            if len(group) < 2:
                continue
            labels = {r["label"] for r in group}
            ids = [r["path"] for r in group]
            if len(labels) > 1:
                for r in group:
                    r["issues"].append("label_conflict")
                    r["duplicate_of"] = [p for p in ids if p != r["path"]]
            else:
                for r in group[1:]:
                    r["issues"].append("duplicate")
                    r["duplicate_of"] = [group[0]["path"]]

        # Near duplicates via dHash Hamming distance (vectorised, O(n^2) but cheap).
        max_dist = int(settings["near_duplicate_distance"])
        uniq = [r for r in decoded if not ({"duplicate", "label_conflict", "corrupted"} & set(r["issues"]))]
        if max_dist > 0 and len(uniq) > 1:
            hashes = np.array([int(r["dhash"], 16) for r in uniq], dtype=np.uint64)
            popcount = getattr(np, "bitwise_count", None)
            for i in range(len(uniq) - 1):
                x = hashes[i + 1 :] ^ hashes[i]
                dist = popcount(x) if popcount else np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1)
                for j in np.nonzero(dist <= max_dist)[0]:
                    a, b = uniq[i], uniq[i + 1 + int(j)]
                    for r, other in ((a, b), (b, a)):
                        r.setdefault("near_duplicates", []).append(other["path"])
            for r in uniq:
                if r.get("near_duplicates"):
                    r["issues"].append("near_duplicate")
                    r["near_duplicates"] = r["near_duplicates"][:10]

        for r in records:
            sev = [ISSUES[i][0] for i in r["issues"]]
            r["status"] = "excluded" if "error" in sev else ("warning" if "warning" in sev else "ok")

    @staticmethod
    def _build_report(records, settings, unknown_folders, missing, ignored_files, seconds) -> dict[str, Any]:
        rec_target = int(settings["recommended_per_class"])
        min_target = int(settings["min_per_class"])
        per_class = []
        for c in CLASSES:
            rs = [r for r in records if r["label"] == c["key"]]
            usable = [r for r in rs if r["status"] != "excluded"]
            issue_counts = Counter(i for r in rs for i in r["issues"])
            per_class.append(
                {
                    **c,
                    "total_files": len(rs),
                    "usable": len(usable),
                    "excluded": sum(1 for r in rs if r["status"] == "excluded"),
                    "warnings": sum(1 for r in rs if r["status"] == "warning"),
                    "participants": len({r["participant"] for r in usable if r["participant"]}),
                    "with_participant": sum(1 for r in usable if r["participant"]),
                    "issue_counts": dict(issue_counts),
                    "folder_missing": c["key"] in missing,
                }
            )

        usable_counts = np.array([c["usable"] for c in per_class], dtype=float)
        total_usable = int(usable_counts.sum())
        # Balance is measured over the classes that have images (an empty class is reported separately).
        nz = usable_counts[usable_counts > 0]
        mx = nz.max() if nz.size else 0.0
        mn = nz.min() if nz.size else 0.0
        mean = nz.mean() if nz.size else 0
        cv_counts = nz
        balance_ratio = float(mn / mx) if mx > 0 else 0.0
        cv = float(cv_counts.std() / mean) if mean > 0 else 0.0
        if total_usable == 0:
            balance_status = "empty"
        elif balance_ratio >= 0.8:
            balance_status = "balanced"
        elif balance_ratio >= 0.5:
            balance_status = "moderate"
        else:
            balance_status = "imbalanced"

        usable_records = [r for r in records if r["status"] != "excluded"]
        participants = sorted({r["participant"] for r in usable_records if r["participant"]})
        with_pid = sum(1 for r in usable_records if r["participant"])
        pid_coverage = with_pid / len(usable_records) if usable_records else 0.0
        issue_totals = Counter(i for r in records for i in r["issues"])

        checks = []

        def check(cid, label, status, detail):
            checks.append({"id": cid, "label": label, "status": status, "detail": detail})

        check(
            "folders",
            "All 8 classes have images",
            "warn" if missing else "pass",
            f"No images for: {', '.join(missing)} - the model cannot learn {'this class' if len(missing) == 1 else 'these classes'}"
            if missing
            else "angry, neutral, sad, happy, sigma, disgust, fear, surprise",
        )
        # A class with no images at all is simply not learned (warning above);
        # a class with a handful of images is a real problem.
        empty = [c["key"] for c in per_class if 0 < c["usable"] < min_target]
        check(
            "minimum",
            f"Every class with images has at least {min_target} usable images",
            "fail" if empty else "pass",
            f"Not enough images: {', '.join(empty)}" if empty else "Minimum met",
        )
        below = [c["key"] for c in per_class if 0 < c["usable"] < rec_target]
        check(
            "recommended",
            f"Recommended size ({rec_target}+ per class)",
            "warn" if below else "pass",
            f"{len(below)} class(es) below target" if below else "All classes meet the target",
        )
        bad = issue_totals.get("corrupted", 0) + issue_totals.get("unsupported_format", 0) + issue_totals.get("too_small", 0)
        check("integrity", "Corrupted / unsupported / tiny files", "warn" if bad else "pass", f"{bad} file(s) excluded" if bad else "None found")
        dups = issue_totals.get("duplicate", 0)
        conflicts = issue_totals.get("label_conflict", 0)
        check("duplicates", "Exact duplicates", "warn" if dups else "pass", f"{dups} extra copies excluded" if dups else "None found")
        check(
            "conflicts",
            "Same photo in two classes",
            "warn" if conflicts else "pass",
            f"{conflicts} file(s) with conflicting labels excluded" if conflicts else "None found",
        )
        near = issue_totals.get("near_duplicate", 0)
        given_split = any(r.get("predefined_split") for r in usable_records)
        check(
            "near_duplicates",
            "Near duplicates",
            "warn" if near else "pass",
            (f"{near} image(s)" + (" - the dataset's own split is kept as given" if given_split else " - kept together in the same split"))
            if near
            else "None found",
        )
        check(
            "balance",
            "Class balance",
            {"balanced": "pass", "moderate": "warn", "imbalanced": "warn"}.get(balance_status, "fail"),
            (f"Smallest/largest class = {balance_ratio:.0%}" + (" - class weights will compensate" if balance_status == "imbalanced" else ""))
            if total_usable
            else "No images yet",
        )
        predefined = Counter(r.get("predefined_split") for r in usable_records if r.get("predefined_split"))
        if predefined:
            pstatus = "pass" if predefined.get("test") else "warn"
            pdetail = "Split given by the dataset folders: " + ", ".join(f"{k} {v}" for k, v in sorted(predefined.items()))
            if not predefined.get("test"):
                pdetail += " (no test/ folder - a test set will be carved from train)"
            check("participants", "Train / test split", pstatus, pdetail)
        elif len(participants) >= 3 and pid_coverage >= 0.5:
            pstatus, pdetail = "pass", f"{len(participants)} participants, {pid_coverage:.0%} of images labelled"
        elif participants:
            pstatus, pdetail = "warn", f"{len(participants)} participant(s), {pid_coverage:.0%} of images labelled"
        else:
            pstatus, pdetail = "warn", "No participant IDs found - split will be per image (leakage risk)"
        if not predefined:
            check("participants", "Participant IDs (leakage prevention)", pstatus, pdetail)
        quality = sum(issue_totals.get(k, 0) for k in ("blurry", "too_dark", "too_bright"))
        check("quality", "Image quality", "warn" if quality else "pass", f"{quality} quality warning(s)" if quality else "No problems detected")

        statuses = {c["status"] for c in checks}
        overall = "not_ready" if "fail" in statuses else ("ready_with_warnings" if "warn" in statuses else "ready")

        sizes = [(r["width"], r["height"]) for r in usable_records if "width" in r]
        return {
            "scanned_at": now_iso(),
            "scan_seconds": round(seconds, 2),
            "dataset_dir": str(DATASET_DIR),
            "classes": per_class,
            "totals": {
                "files": len(records),
                "usable": total_usable,
                "excluded": sum(1 for r in records if r["status"] == "excluded"),
                "warnings": sum(1 for r in records if r["status"] == "warning"),
                "ignored_non_images": ignored_files,
                "participants": len(participants),
                "participant_coverage": round(pid_coverage, 4),
                "predefined_split": dict(predefined),
                "grayscale_fraction": round(sum(1 for r in usable_records if r.get("grayscale")) / len(usable_records), 4) if usable_records else 0.0,
                "median_width": int(np.median([s[0] for s in sizes])) if sizes else 0,
                "median_height": int(np.median([s[1] for s in sizes])) if sizes else 0,
                "bytes": int(sum(r.get("bytes", 0) for r in records)),
            },
            "balance": {
                "status": balance_status,
                "min_max_ratio": round(balance_ratio, 4),
                "coefficient_of_variation": round(cv, 4),
                "largest": per_class[int(usable_counts.argmax())]["key"] if total_usable else None,
                "smallest": per_class[int(np.where(usable_counts > 0, usable_counts, np.inf).argmin())]["key"] if total_usable else None,
            },
            "participants": participants,
            "issue_totals": dict(issue_totals),
            "issue_definitions": {k: {"severity": v[0], "message": v[1]} for k, v in ISSUES.items()},
            "checks": checks,
            "status": overall,
            "unknown_folders": unknown_folders,
            "missing_folders": missing,
            "settings": {
                "participant_regex": settings["participant_regex"],
                "min_per_class": min_target,
                "recommended_per_class": rec_target,
                "min_image_size": settings["min_image_size"],
            },
            "images": records,
        }


scanner = DatasetScanner()


def usable_images(report: dict[str, Any]) -> list[dict]:
    return [r for r in report.get("images", []) if r.get("status") != "excluded"]
