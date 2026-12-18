"""Command-line evaluation of a training run (or the active model).

Examples (run inside backend/):
    python -m evaluation.evaluate                 # evaluate the active model's run
    python -m evaluation.evaluate --run 20261216-101500_mobilenetv2
    python -m evaluation.evaluate --list
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main() -> int:
    from api.model_routes import _re_evaluate
    from models.registry import active_model_info, list_runs
    from utils.config import CLASSES, ensure_dirs

    p = argparse.ArgumentParser(description="Evaluate a trained EMOTION AI 8 model on the held-out test split.")
    p.add_argument("--run", help="run id (default: the active model)")
    p.add_argument("--list", action="store_true", help="list training runs")
    a = p.parse_args()
    ensure_dirs()

    if a.list:
        for r in list_runs():
            flag = "*" if r.get("active") else " "
            print(f"{flag} {r['run_id']:40s} {r.get('status', ''):10s} val_acc={r.get('best_val_accuracy')} test_acc={r.get('test_accuracy')} macro_f1={r.get('test_macro_f1')}")
        return 0

    run_id = a.run or (active_model_info() or {}).get("run_id")
    if not run_id:
        print("No active model. Train one first:  python -m training.train --arch mobilenetv2")
        return 1
    ev = _re_evaluate(run_id)
    m = ev["metrics"]
    print(f"\nRun {run_id} - evaluated on the {ev['evaluated_on']} split ({m['n']} images)")
    for w in ev.get("warnings", []):
        print("WARNING:", w)
    print(f"Accuracy        {m['accuracy']:.4f}")
    print(f"Top-2 accuracy  {m['top2_accuracy']}")
    print(f"Macro P/R/F1    {m['macro']['precision']:.4f} / {m['macro']['recall']:.4f} / {m['macro']['f1']:.4f}")
    print(f"Temperature     {ev['temperature']}   ECE {ev['calibration']['ece_before']} -> {ev['calibration']['ece_after']}\n")
    print(m["classification_report"])
    print("Confusion matrix (rows = true, columns = predicted):")
    names = [c["key"][:7] for c in CLASSES]
    print(" " * 9 + " ".join(f"{n:>7s}" for n in names))
    for n, row in zip(names, m["confusion_matrix"]):
        print(f"{n:>8s} " + " ".join(f"{v:7d}" for v in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
