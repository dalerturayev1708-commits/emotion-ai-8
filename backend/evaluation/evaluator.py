"""Model evaluation: confusion matrix, precision / recall / F1, calibration.

Calibration: modern CNNs are often over-confident. We fit a single
temperature T on the *validation* set (minimising negative log-likelihood)
and report test metrics with softmax(logits / T). T only rescales
confidence; it never changes which class is predicted, so accuracy is
unaffected. The live detector uses the same T, so the percentages shown on
screen are calibrated probabilities rather than raw softmax outputs.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from utils.config import CLASS_KEYS, CLASSES, NUM_CLASSES
from utils.io import now_iso

log = logging.getLogger("emotion.evaluation")


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def logits_model(model):
    import keras

    try:
        return keras.Model(model.inputs, model.get_layer("logits").output)
    except ValueError:
        return None


def predict_logits(model, items: list[dict], image_size: int, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    from training.pipeline import make_dataset

    if not items:
        return np.zeros((0, NUM_CLASSES)), np.zeros((0,), dtype=int)
    ds = make_dataset(items, image_size, batch_size, training=False)
    lm = logits_model(model)
    if lm is not None:
        logits = lm.predict(ds, verbose=0)
    else:  # older/foreign model without a logits layer: recover log-probabilities
        logits = np.log(np.clip(model.predict(ds, verbose=0), 1e-7, 1.0))
    labels = np.array([CLASS_KEYS.index(it["label"]) for it in items])
    return logits.astype(np.float64), labels


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return float("nan")
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(labels) == 0:
        return float("nan")
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) fitted on held-out validation data."""
    if len(labels) < 16:
        return 1.0
    from scipy.optimize import minimize_scalar

    # Bounded to a sane range: with a tiny or perfectly separated validation set
    # the NLL keeps falling as T -> 0, which would make the model look falsely certain.
    res = minimize_scalar(lambda t: nll(softmax(logits / t), labels), bounds=(0.5, 5.0), method="bounded")
    if not res.success:
        return 1.0
    t = float(res.x)
    # Only use the fitted T if it actually improves validation NLL.
    if nll(softmax(logits / t), labels) > nll(softmax(logits), labels) - 1e-4:
        return 1.0
    return round(t, 4)


def compute_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
        top_k_accuracy_score,
    )

    preds = probs.argmax(axis=1)
    idx = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(labels, preds, labels=idx, average=None, zero_division=0)
    # Averages only over classes that occur in this set: a class with no images
    # (e.g. not collected) would otherwise add a meaningless 0 to the macro average.
    present = [i for i in idx if s[i] > 0] or idx
    macro = precision_recall_fscore_support(labels, preds, labels=present, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, preds, labels=present, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=idx)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    try:
        top2 = float(top_k_accuracy_score(labels, probs, k=2, labels=idx))
    except ValueError:
        top2 = None
    report_text = classification_report(
        labels, preds, labels=present, target_names=[CLASSES[i]["en"] for i in present], zero_division=0, digits=3
    )
    per_class = []
    for i, c in enumerate(CLASSES):
        per_class.append(
            {
                "key": c["key"],
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(s[i]),
            }
        )
    return {
        "n": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "top2_accuracy": None if top2 is None else round(top2, 4),
        "classes_evaluated": [CLASS_KEYS[i] for i in present],
        "macro": {"precision": round(float(macro[0]), 4), "recall": round(float(macro[1]), 4), "f1": round(float(macro[2]), 4)},
        "weighted": {"precision": round(float(weighted[0]), 4), "recall": round(float(weighted[1]), 4), "f1": round(float(weighted[2]), 4)},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "classification_report": report_text,
    }


def evaluate_model(
    model_path: Path,
    val_items: list[dict],
    test_items: list[dict],
    image_size: int,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a saved model. ``*_items`` must already carry ``cached_path``."""
    import keras

    model = keras.models.load_model(model_path, compile=False)
    if progress_cb:
        progress_cb("Computing validation logits for calibration")
    val_logits, val_labels = predict_logits(model, val_items, image_size)
    temperature = fit_temperature(val_logits, val_labels) if len(val_labels) else 1.0

    evaluated_on = "test"
    eval_items, (logits, labels) = test_items, (None, None)
    if test_items:
        if progress_cb:
            progress_cb(f"Evaluating on {len(test_items)} held-out test images")
        logits, labels = predict_logits(model, test_items, image_size)
    elif val_items:
        evaluated_on = "validation"
        eval_items, logits, labels = val_items, val_logits, val_labels
    else:
        raise ValueError("No validation or test images available to evaluate the model.")

    raw_probs = softmax(logits)
    cal_probs = softmax(logits / temperature)
    metrics = compute_metrics(cal_probs, labels)

    # A small gallery of mistakes for the dashboard (paths are dataset-relative).
    preds = cal_probs.argmax(axis=1)
    wrong = np.nonzero(preds != labels)[0]
    wrong = wrong[np.argsort(-cal_probs[wrong, preds[wrong]])][:24]
    mistakes = [
        {
            "path": eval_items[i]["path"],
            "true": CLASS_KEYS[labels[i]],
            "pred": CLASS_KEYS[preds[i]],
            "confidence": round(float(cal_probs[i, preds[i]]), 4),
        }
        for i in wrong
    ]
    return {
        "evaluated_at": now_iso(),
        "evaluated_on": evaluated_on,
        "class_names": CLASS_KEYS,
        "temperature": temperature,
        "calibration": {
            "temperature": temperature,
            "fitted_on": "validation" if len(val_labels) >= 16 else "not fitted (validation set too small)",
            "ece_before": round(expected_calibration_error(raw_probs, labels), 4),
            "ece_after": round(expected_calibration_error(cal_probs, labels), 4),
            "nll_before": round(nll(raw_probs, labels), 4),
            "nll_after": round(nll(cal_probs, labels), 4),
        },
        "validation_accuracy": round(float((val_logits.argmax(1) == val_labels).mean()), 4) if len(val_labels) else None,
        "metrics": metrics,
        "mistakes": mistakes,
        "no_face_in_eval": sum(1 for it in eval_items if it.get("no_face")),
    }
