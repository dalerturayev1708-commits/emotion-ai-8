"""Training job manager: scan -> split -> face crops -> train -> evaluate -> promote.

A job can train several architectures one after another so their *actual*
performance can be compared on the same split. Progress (phase, epoch,
batch, metrics history and logs) is kept in memory for the dashboard and
written to each run's folder so nothing is lost if the page is closed.
"""
from __future__ import annotations

import copy
import logging
import math
import os
import threading
import time
import traceback
from datetime import datetime
from typing import Any

from dataset.preprocess import PRECROPPED_FACE_MARGIN, prepare_images
from dataset.scanner import scanner
from dataset.splitter import ensure_split, split_summary
from models.architectures import ARCHITECTURES, build_model, unfreeze_top
from models.registry import active_model_info, promote_run, update_summary
from utils.config import CLASS_KEYS, NUM_CLASSES, RUNS_DIR
from utils.heavy import import_ml
from utils.io import now_iso, write_json
from utils.settings import get_settings

log = logging.getLogger("emotion.training")

DEFAULT_CONFIG: dict[str, Any] = {
    "architectures": ["mobilenetv2"],
    "epochs": 25,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "optimizer": "adam",
    "fine_tune_epochs": 10,
    "fine_tune_lr_factor": 0.1,
    "early_stopping_patience": 6,
    "augmentation": True,
    "class_weights": True,
    "face_crop": True,
    "image_size": 224,
    "seed": 42,
}
OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_CONFIG)
    out.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_CONFIG})
    archs = out["architectures"]
    if isinstance(archs, str):
        archs = [archs]
    archs = [a for a in dict.fromkeys(archs) if a in ARCHITECTURES]
    if not archs:
        raise ValueError(f"Select at least one architecture: {', '.join(ARCHITECTURES)}")
    out["architectures"] = archs
    out["epochs"] = int(out["epochs"])
    out["batch_size"] = int(out["batch_size"])
    out["fine_tune_epochs"] = int(out["fine_tune_epochs"])
    out["early_stopping_patience"] = int(out["early_stopping_patience"])
    out["image_size"] = int(out["image_size"])
    out["learning_rate"] = float(out["learning_rate"])
    out["fine_tune_lr_factor"] = float(out["fine_tune_lr_factor"])
    out["seed"] = int(out["seed"])
    if not 1 <= out["epochs"] <= 500:
        raise ValueError("epochs must be between 1 and 500")
    if not 0 <= out["fine_tune_epochs"] <= 200:
        raise ValueError("fine_tune_epochs must be between 0 and 200")
    if not 1 <= out["batch_size"] <= 512:
        raise ValueError("batch_size must be between 1 and 512")
    if not 1e-6 <= out["learning_rate"] <= 1.0:
        raise ValueError("learning_rate must be between 1e-6 and 1")
    if out["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
    if out["image_size"] not in (96, 128, 160, 192, 224):
        raise ValueError("image_size must be one of 96, 128, 160, 192, 224")
    for k in ("augmentation", "class_weights", "face_crop"):
        out[k] = bool(out[k])
    return out


def make_optimizer(name: str, lr: float):
    import keras

    if name == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr)
    return keras.optimizers.Adam(learning_rate=lr)


class StopRequested(Exception):
    pass


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.echo_logs = False  # CLI mode prints logs to stdout
        self.state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "state": "idle",  # idle | running | completed | failed | stopped
            "phase": None,  # scan | split | prepare | train | evaluate | promote
            "message": "No training job has been started in this session.",
            "job_id": None,
            "config": None,
            "started_at": None,
            "finished_at": None,
            "progress": {"overall": 0.0, "phase": 0.0},
            "current": None,
            "runs": [],
            "logs": [],
            "error": None,
            "dataset": None,
            "split": None,
            "preprocessing": None,
            "best_run": None,
        }

    # ------------------------------------------------------------------ public API
    def status(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.state)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, config: dict[str, Any]) -> dict[str, Any]:
        cfg = validate_config(config)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("A training job is already running.")
            self._stop.clear()
            self.state = self._idle_state()
            self.state.update(
                state="running",
                job_id=datetime.now().strftime("%Y%m%d-%H%M%S"),
                config=cfg,
                started_at=now_iso(),
                message="Starting...",
            )
            self._thread = threading.Thread(target=self._run_job, args=(cfg,), name="training-job", daemon=True)
            self._thread.start()
        return self.status()

    def run_sync(self, config: dict[str, Any]) -> dict[str, Any]:
        """Blocking variant used by the command-line trainer."""
        cfg = validate_config(config)
        self.echo_logs = True
        self.state = self._idle_state()
        self.state.update(state="running", job_id=datetime.now().strftime("%Y%m%d-%H%M%S"), config=cfg, started_at=now_iso())
        self._run_job(cfg)
        return self.status()

    def stop(self) -> bool:
        if not self.is_running():
            return False
        self._stop.set()
        self._log("Stop requested - finishing the current step (the best checkpoint is kept)...", "warning")
        return True

    # ------------------------------------------------------------------ helpers
    def _set(self, **fields) -> None:
        with self._lock:
            for k, v in fields.items():
                if k == "progress":
                    self.state["progress"].update(v)
                elif k == "current" and v is not None and self.state.get("current"):
                    self.state["current"].update(v)
                else:
                    self.state[k] = v

    def _log(self, msg: str, level: str = "info") -> None:
        # Lines about the photos themselves are kept for the terminal but not sent to the website (api/public.py).
        private = self.state.get("phase") in ("scan", "split", "prepare") or msg.startswith("Class weights")
        entry = {"t": now_iso(), "level": level, "msg": msg, "private": private}
        with self._lock:
            self.state["logs"].append(entry)
            if len(self.state["logs"]) > 600:
                self.state["logs"] = self.state["logs"][-600:]
        getattr(log, "warning" if level == "warning" else ("error" if level == "error" else "info"))(msg)
        if self.echo_logs:
            print(f"[{level.upper():7}] {msg}", flush=True)

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise StopRequested()

    # ------------------------------------------------------------------ the job
    def _run_job(self, cfg: dict[str, Any]) -> None:
        settings = get_settings()
        try:
            # 1. Scan ----------------------------------------------------------------
            self._set(phase="scan", message="Scanning dataset folders")
            self._log("Scanning dataset folders (only new/changed files are analysed)...")
            report = scanner.scan_blocking(lambda d, t: self._set(progress={"phase": d / max(t, 1)}))
            totals = report["totals"]
            self._log(f"Found {totals['usable']} usable images ({totals['excluded']} excluded) across {NUM_CLASSES} classes.")
            too_few = [c["key"] for c in report["classes"] if 0 < c["usable"] < settings["min_per_class"]]
            no_data = [c["key"] for c in report["classes"] if c["usable"] == 0]
            if len(no_data) > len(CLASS_KEYS) - 2:
                raise ValueError("At least two classes need images to train a model.")
            if no_data:
                self._log(
                    f"No images for: {', '.join(no_data)}. The model is trained on the other classes and will never predict "
                    f"{'this class' if len(no_data) == 1 else 'these classes'}.",
                    "warning",
                )
            if too_few:
                raise ValueError(
                    f"Not enough images in: {', '.join(too_few)} (minimum {settings['min_per_class']} per class). "
                    "Add photos to these folders and refresh."
                )
            self._set(dataset={"usable": totals["usable"], "participants": totals["participants"], "per_class": {c["key"]: c["usable"] for c in report["classes"]}})
            self._check_stop()

            # 2. Split ---------------------------------------------------------------
            self._set(phase="split", message="Creating leakage-aware split", progress={"phase": 0.0})
            split = ensure_split(report)
            summ = split_summary(split)
            self._set(split=summ)
            self._log(
                f"Split ({split['mode']}-level): train {summ['totals']['train']}, "
                f"validation {summ['totals']['validation']}, test {summ['totals']['test']}."
            )
            for w in split["warnings"]:
                self._log(w, "warning")
            train_items = [dict(r) for r in split["splits"]["train"]]
            val_items = [dict(r) for r in split["splits"]["validation"]]
            test_items = [dict(r) for r in split["splits"]["test"]]
            missing_train = [k for k in CLASS_KEYS if k not in no_data and not any(r["label"] == k for r in train_items)]
            if missing_train:
                raise ValueError(f"The training split has no images for: {', '.join(missing_train)}.")
            cfg["trained_classes"] = [k for k in CLASS_KEYS if any(r["label"] == k for r in train_items)]
            # Remember whether the training photos were grayscale, so the live
            # camera image can be converted the same way (same input distribution).
            gray_by_path = {r["path"]: bool(r.get("grayscale")) for r in report["images"]}
            gray_frac = sum(gray_by_path.get(r["path"], False) for r in train_items) / max(len(train_items), 1)
            cfg["color_mode"] = "grayscale" if gray_frac >= 0.9 else "rgb"
            if cfg["color_mode"] == "grayscale":
                self._log(f"{gray_frac:.0%} of the training images are grayscale - the live camera image will be converted to grayscale too.")
            if not val_items:
                raise ValueError("The validation split is empty. Add more images/participants or change the split ratios.")
            self._check_stop()

            # 3. Face crops -----------------------------------------------------------
            self._set(phase="prepare", message="Detecting and cropping faces", progress={"phase": 0.0})
            all_items = train_items + val_items + test_items
            prep = prepare_images(
                all_items,
                cfg["image_size"],
                cfg["face_crop"],
                settings["face_margin"],
                settings["face_detector"],
                settings["min_face_confidence"],
                progress_cb=lambda d, t: self._set(progress={"phase": d / max(t, 1)}),
                should_stop=self._stop.is_set,
            )
            self._check_stop()
            cfg["face_margin"] = settings["face_margin"]
            if prep.get("precropped", 0) > 0.5 * max(prep["total"], 1):
                cfg["live_face_margin"] = PRECROPPED_FACE_MARGIN
            self._set(preprocessing=prep)
            if cfg["face_crop"]:
                if prep.get("precropped"):
                    self._log(f"{prep['precropped']} small images are already face crops - used as they are (no detection).")
                if prep.get("precropped", 0) < prep["total"]:
                    self._log(
                        f"Face crops ready using {prep['detector']}: {prep['faces_found']} faces found, "
                        f"{prep['no_face']} images without a detectable face (centre crop used), "
                        f"{prep['cached']} reused from cache."
                    )
                if prep["no_face"] > 0.2 * max(prep["total"], 1):
                    self._log("More than 20% of images have no detectable face - check those photos.", "warning")
            if prep["failed"]:
                self._log(f"{prep['failed']} images failed to load and were skipped.", "warning")
            train_items = [r for r in train_items if "cached_path" in r]
            val_items = [r for r in val_items if "cached_path" in r]
            test_items = [r for r in test_items if "cached_path" in r]

            # 4. Train each architecture -------------------------------------------------
            completed: list[dict] = []
            n = len(cfg["architectures"])
            for i, arch in enumerate(cfg["architectures"]):
                self._check_stop()
                summary = self._train_one(arch, i, n, cfg, train_items, val_items, test_items, summ, report, prep)
                if summary:
                    completed.append(summary)

            # 5. Compare & promote -----------------------------------------------------------
            if completed:
                best = max(completed, key=lambda s: (s.get("best_val_accuracy") or 0, -(s.get("best_val_loss") or 9e9)))
                self._set(best_run=best["run_id"])
                if len(completed) > 1:
                    self._log("Comparison (selected by validation accuracy; test set kept for reporting):")
                    for s in completed:
                        self._log(
                            f"  {s['architecture_label']}: val acc {s.get('best_val_accuracy', 0):.3f}, "
                            f"test acc {s.get('test_accuracy') if s.get('test_accuracy') is not None else 'n/a'}, "
                            f"test macro-F1 {s.get('test_macro_f1') if s.get('test_macro_f1') is not None else 'n/a'}"
                        )
                # Never let a weaker run silently replace a stronger model that was
                # validated on the very same split (it can still be activated by hand).
                active = active_model_info() or {}
                same_split = (active.get("dataset") or {}).get("split_fingerprint") == best["dataset"]["split_fingerprint"]
                keep_active = same_split and (active.get("best_val_accuracy") or 0) > (best.get("best_val_accuracy") or 0)
                if settings["auto_promote"] and keep_active:
                    self._log(
                        f"The active model ({active.get('architecture_label')}) has a higher validation accuracy "
                        f"({active['best_val_accuracy']:.3f} vs {best.get('best_val_accuracy') or 0:.3f}) and stays active."
                    )
                elif settings["auto_promote"]:
                    self._set(phase="promote", message="Saving best model")
                    promote_run(best["run_id"])
                    self._log(f"Saved {best['architecture_label']} as models/best_emotion_model.keras")
                    try:
                        from detection.predictor import predictor

                        predictor.reload()
                        self._log("Live detector reloaded with the new model.")
                    except Exception as exc:
                        self._log(f"Model saved but live reload failed: {exc}", "warning")
            self._set(state="completed", phase=None, message="Training job finished", finished_at=now_iso(), progress={"overall": 1.0, "phase": 1.0})
            self._log("Training job finished.")
        except StopRequested:
            self._set(state="stopped", phase=None, message="Stopped by user", finished_at=now_iso())
            self._log("Training job stopped by user.", "warning")
        except Exception as exc:
            log.debug(traceback.format_exc())
            phase = self.state.get("phase")
            run_id = (self.state.get("current") or {}).get("run_id")
            if run_id and phase in ("train", "evaluate"):
                try:
                    update_summary(run_id, status="failed", finished_at=now_iso(), error=str(exc))
                except Exception:
                    pass
            self._set(state="failed", phase=None, message=str(exc), error=str(exc), finished_at=now_iso())
            self._log(f"Training failed: {type(exc).__name__}: {exc}", "error")
            # Our own dataset/config checks raise ValueError with a clear message;
            # anything during training itself gets the traceback.
            if not isinstance(exc, ValueError) or phase in ("prepare", "train", "evaluate", "promote"):
                self._log(traceback.format_exc(limit=8), "error")

    def _train_one(self, arch, index, n_archs, cfg, train_items, val_items, test_items, split_summ, report, prep) -> dict | None:
        import_ml()
        import keras
        import numpy as np

        from evaluation.evaluator import evaluate_model
        from training.pipeline import make_dataset

        meta = ARCHITECTURES[arch]
        run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{arch}"
        d = RUNS_DIR / run_id
        d.mkdir(parents=True, exist_ok=True)
        model_path = d / "model.keras"
        t_start = time.time()
        fine_tune = meta["transfer"] and cfg["fine_tune_epochs"] > 0
        total_epochs = cfg["epochs"] + (cfg["fine_tune_epochs"] if fine_tune else 0)
        dataset_info = {
            "usable_images": report["totals"]["usable"],
            "participants": report["totals"]["participants"],
            "split_mode": split_summ["mode"],
            "split_fingerprint": split_summ["fingerprint"],
            "train": len(train_items),
            "validation": len(val_items),
            "test": len(test_items),
        }
        write_json(d / "config.json", {**cfg, "architecture": arch, "split": split_summ, "preprocessing": prep})
        summary = update_summary(
            run_id,
            job_id=self.state.get("job_id"),
            architecture=arch,
            architecture_label=meta["label"],
            status="running",
            started_at=now_iso(),
            dataset=dataset_info,
        )
        history: dict[str, list] = {"epoch": [], "loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "lr": [], "phase": [], "seconds": []}
        self._set(
            phase="train",
            message=f"Training {meta['label']} ({index + 1}/{n_archs})",
            current={},
        )
        with self._lock:
            self.state["current"] = {
                "run_id": run_id,
                "architecture": arch,
                "label": meta["label"],
                "index": index,
                "total": n_archs,
                "epoch": 0,
                "total_epochs": total_epochs,
                "batch": 0,
                "total_batches": 0,
                "stage": "head" if meta["transfer"] else "full",
                "batch_metrics": {},
                "history": history,
            }
        self._log(f"=== {meta['label']} | run {run_id} ===")

        keras.utils.set_random_seed(cfg["seed"])
        keras.backend.clear_session()
        notes: list[str] = []
        model, base = build_model(arch, NUM_CLASSES, cfg["image_size"], notes)
        for note in notes:
            self._log(note, "warning")
        params = int(model.count_params())
        trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
        self._log(f"Model built: {params:,} parameters ({trainable:,} trainable).")
        update_summary(run_id, params=params)

        bs = cfg["batch_size"]
        train_ds = make_dataset(train_items, cfg["image_size"], bs, training=True, augment=cfg["augmentation"], seed=cfg["seed"])
        val_ds = make_dataset(val_items, cfg["image_size"], bs, training=False)
        steps = math.ceil(len(train_items) / bs)

        class_weight = None
        if cfg["class_weights"]:
            from sklearn.utils.class_weight import compute_class_weight

            y = np.array([CLASS_KEYS.index(r["label"]) for r in train_items])
            present = np.unique(y)
            w = compute_class_weight("balanced", classes=present, y=y)
            class_weight = {int(c): float(v) for c, v in zip(present, w)}
            self._log("Class weights: " + ", ".join(f"{CLASS_KEYS[c]}={v:.2f}" for c, v in class_weight.items()))

        manager = self

        class Progress(keras.callbacks.Callback):
            def __init__(self, stage: str):
                super().__init__()
                self.stage = stage
                self.t_epoch = time.time()

            def on_epoch_begin(self, epoch, logs=None):
                self.t_epoch = time.time()
                manager._set(current={"epoch": epoch + 1, "batch": 0, "total_batches": steps, "stage": self.stage})

            def on_train_batch_end(self, batch, logs=None):
                logs = logs or {}
                cur = manager.state.get("current") or {}
                ep = cur.get("epoch", 1)
                frac = ((ep - 1) + (batch + 1) / steps) / total_epochs
                manager._set(
                    current={"batch": batch + 1, "batch_metrics": {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))}},
                    progress={"phase": min(frac, 1.0), "overall": min((index + frac) / n_archs, 1.0)},
                )
                if manager._stop.is_set():
                    self.model.stop_training = True

            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                try:
                    lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                except Exception:
                    lr = None
                with manager._lock:
                    history["epoch"].append(epoch + 1)
                    history["loss"].append(float(logs.get("loss", float("nan"))))
                    history["accuracy"].append(float(logs.get("accuracy", float("nan"))))
                    history["val_loss"].append(float(logs.get("val_loss", float("nan"))))
                    history["val_accuracy"].append(float(logs.get("val_accuracy", float("nan"))))
                    history["lr"].append(lr)
                    history["phase"].append(self.stage)
                    history["seconds"].append(round(time.time() - self.t_epoch, 2))
                write_json(d / "history.json", history)
                manager._log(
                    f"Epoch {epoch + 1}/{total_epochs} [{self.stage}] loss {logs.get('loss', 0):.4f} "
                    f"acc {logs.get('accuracy', 0):.4f} | val_loss {logs.get('val_loss', 0):.4f} "
                    f"val_acc {logs.get('val_accuracy', 0):.4f} | {time.time() - self.t_epoch:.1f}s"
                )

        class SafeCheckpoint(keras.callbacks.Callback):
            """Save the best model atomically (temp file, then rename).

            Keras' ModelCheckpoint writes straight into model.keras: when Windows
            runs out of commit memory mid-save the file is left truncated and the
            exception ends the whole job. Here a failed save is logged, the last
            good checkpoint is kept, and training continues.
            """

            def __init__(self, threshold=None):
                super().__init__()
                self.best = threshold

            def on_epoch_end(self, epoch, logs=None):
                v = (logs or {}).get("val_accuracy")
                if v is None or (self.best is not None and v <= self.best):
                    return
                tmp = model_path.with_name("model.tmp.keras")
                try:
                    self.model.save(tmp)
                    os.replace(tmp, model_path)
                    self.best = v
                except Exception as exc:  # MemoryError, OSError, "I/O operation on closed file" ...
                    tmp.unlink(missing_ok=True)
                    manager._log(
                        f"Could not save the checkpoint after epoch {epoch + 1} ({type(exc).__name__}: {exc}). "
                        "The previous best checkpoint is kept. This usually means the computer is out of memory - "
                        "close other programs or enlarge the Windows page file.",
                        "warning",
                    )

        def callbacks(stage: str, threshold=None):
            return [
                Progress(stage),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["early_stopping_patience"], restore_best_weights=True, verbose=0),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, cfg["early_stopping_patience"] // 2), min_lr=1e-6, verbose=0),
                SafeCheckpoint(threshold),
            ]

        loss = keras.losses.SparseCategoricalCrossentropy()
        model.compile(optimizer=make_optimizer(cfg["optimizer"], cfg["learning_rate"]), loss=loss, metrics=["accuracy"])
        stage1 = "head" if meta["transfer"] else "full"
        model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], class_weight=class_weight, callbacks=callbacks(stage1), verbose=0)

        if fine_tune and not self._stop.is_set():
            n_unfrozen = unfreeze_top(base, meta.get("fine_tune_layers", 30))
            ft_lr = cfg["learning_rate"] * cfg["fine_tune_lr_factor"]
            self._log(f"Fine-tuning: unfroze the top {n_unfrozen} backbone layers, learning rate {ft_lr:g}.")
            model.compile(optimizer=make_optimizer(cfg["optimizer"], ft_lr), loss=loss, metrics=["accuracy"])
            done = len(history["epoch"])
            best_so_far = max((v for v in history["val_accuracy"] if v == v), default=None)
            self._set(current={"stage": "fine-tune"})
            model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=done,
                epochs=done + cfg["fine_tune_epochs"],
                class_weight=class_weight,
                callbacks=callbacks("fine-tune", best_so_far),
                verbose=0,
            )

        if not model_path.exists():
            model.save(model_path)

        stopped = self._stop.is_set()
        va = [v for v in history["val_accuracy"] if v == v]
        best_idx = int(np.nanargmax(np.array(history["val_accuracy"], dtype=float))) if va else None
        fields = {
            "epochs_trained": len(history["epoch"]),
            "best_epoch": history["epoch"][best_idx] if best_idx is not None else None,
            "best_val_accuracy": round(max(va), 4) if va else None,
            "best_val_loss": round(min(v for v in history["val_loss"] if v == v), 4) if va else None,
            "final_train_accuracy": round(history["accuracy"][-1], 4) if history["accuracy"] else None,
            "duration_seconds": round(time.time() - t_start, 1),
            "trainable_params": trainable,
        }
        if stopped:
            update_summary(run_id, status="stopped", finished_at=now_iso(), **fields)
            self._log(f"{meta['label']} stopped after {fields['epochs_trained']} epochs (best checkpoint kept).", "warning")
            raise StopRequested()

        self._set(phase="evaluate", message=f"Evaluating {meta['label']} on the held-out test set")
        evaluation = evaluate_model(model_path, val_items, test_items, cfg["image_size"], progress_cb=lambda m: self._log(m))
        write_json(d / "evaluation.json", evaluation)
        m = evaluation["metrics"]
        fields.update(
            status="completed",
            finished_at=now_iso(),
            test_accuracy=m["accuracy"],
            test_macro_f1=m["macro"]["f1"],
            test_macro_precision=m["macro"]["precision"],
            test_macro_recall=m["macro"]["recall"],
            evaluated_on=evaluation["evaluated_on"],
            temperature=evaluation["temperature"],
            n_eval=m["n"],
        )
        summary = update_summary(run_id, **fields)
        self._log(
            f"{meta['label']}: {evaluation['evaluated_on']} accuracy {m['accuracy']:.3f}, macro-F1 {m['macro']['f1']:.3f} "
            f"on {m['n']} images (temperature {evaluation['temperature']:.2f})."
        )
        with self._lock:
            self.state["runs"].append(summary)
        return summary


manager = TrainingManager()
