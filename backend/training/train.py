"""Command-line trainer (same pipeline as the dashboard).

Examples (run inside backend/):
    python -m training.train --arch mobilenetv2
    python -m training.train --arch custom_cnn mobilenetv2 --epochs 30 --batch-size 32
    python -m training.train --arch efficientnetb0 --lr 5e-4 --optimizer adamw --fine-tune-epochs 15
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main() -> int:
    from models.architectures import ARCHITECTURES
    from training.trainer import DEFAULT_CONFIG, OPTIMIZERS, manager
    from utils.config import ensure_dirs

    p = argparse.ArgumentParser(description="Train EMOTION AI 8 models on your own dataset.")
    p.add_argument("--arch", nargs="+", default=DEFAULT_CONFIG["architectures"], choices=list(ARCHITECTURES))
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--fine-tune-epochs", type=int, default=DEFAULT_CONFIG["fine_tune_epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["learning_rate"])
    p.add_argument("--optimizer", default=DEFAULT_CONFIG["optimizer"], choices=OPTIMIZERS)
    p.add_argument("--patience", type=int, default=DEFAULT_CONFIG["early_stopping_patience"])
    p.add_argument("--image-size", type=int, default=DEFAULT_CONFIG["image_size"])
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--no-face-crop", action="store_true", help="use whole photos instead of detected faces")
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    a = p.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("emotion.training").propagate = False  # already echoed to stdout
    ensure_dirs()
    cfg = {
        "architectures": a.arch,
        "epochs": a.epochs,
        "fine_tune_epochs": a.fine_tune_epochs,
        "batch_size": a.batch_size,
        "learning_rate": a.lr,
        "optimizer": a.optimizer,
        "early_stopping_patience": a.patience,
        "image_size": a.image_size,
        "augmentation": not a.no_augmentation,
        "class_weights": not a.no_class_weights,
        "face_crop": not a.no_face_crop,
        "seed": a.seed,
    }
    print("Training config:", json.dumps(cfg, indent=2))
    status = manager.run_sync(cfg)
    print(f"\nJob state: {status['state']}  {status['message']}")
    for r in status["runs"]:
        print(
            f"  {r['architecture_label']:38s} val_acc={r.get('best_val_accuracy')}  "
            f"{r.get('evaluated_on')}_acc={r.get('test_accuracy')}  macro_f1={r.get('test_macro_f1')}  run={r['run_id']}"
        )
    if status.get("best_run"):
        print(f"Best run: {status['best_run']}")
    return 0 if status["state"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
