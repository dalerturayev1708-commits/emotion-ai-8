"""Step 3 (project .venv): turn GPU-trained weights into a normal run of the app.

Rebuilds the network(s) with built-in Keras layers, copies the weights, checks
validation accuracy against the GPU result, evaluates with the app's own
evaluator and writes artifacts/runs/<id>. Promotion only happens with --promote
and only if validation accuracy beats the currently active model.

    .venv\\Scripts\\python backend\\training_gpu\\export.py runs\\vgg runs\\resnet --flip --promote
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import keras  # noqa: E402
from keras import layers as L  # noqa: E402

from utils.config import ARTIFACTS_DIR, CLASS_KEYS, RUNS_DIR  # noqa: E402
from utils.io import now_iso, read_json, write_json  # noqa: E402

KEYS7 = [k for k in CLASS_KEYS if k != "sigma"]


def build_net(arch: str, w: dict, tag: str) -> keras.Model:
    """48x48x1 normalised input -> 7 log-probabilities, weights copied from PyTorch."""
    todo = []

    def conv_bn(x, name, stride=1):
        kernel = w[f"{name}.conv.weight"]
        k, n = kernel.shape[2], f"{tag}_{name.replace('.', '_')}"
        if k > 1:
            x = L.ZeroPadding2D(k // 2, name=f"{n}_pad")(x)
        conv = L.Conv2D(kernel.shape[0], k, strides=stride, use_bias=False, name=f"{n}_conv")
        bn = L.BatchNormalization(epsilon=1e-5, name=f"{n}_bn")
        todo.append((conv, [kernel.transpose(2, 3, 1, 0)]))
        todo.append((bn, [w[f"{name}.bn.{p}"] for p in ("weight", "bias", "running_mean", "running_var")]))
        return bn(conv(x))

    def dense(x, name, activation=None):
        layer = L.Dense(w[f"{name}.weight"].shape[0], activation=activation, name=f"{tag}_{name}")
        todo.append((layer, [w[f"{name}.weight"].T, w[f"{name}.bias"]]))
        return layer(x)

    inp = x = keras.Input((48, 48, 1))
    if arch == "vgg":
        b = 0
        while f"blocks.{b}.0.conv.weight" in w:
            j = 0
            while f"blocks.{b}.{j}.conv.weight" in w:
                x = L.ReLU()(conv_bn(x, f"blocks.{b}.{j}"))
                j += 1
            x = L.MaxPooling2D(2)(x)
            b += 1
        x = L.Flatten()(L.Permute((3, 1, 2))(x))  # PyTorch flattens channels first
        x = dense(x, "fc", "relu")
    else:
        x = L.ReLU()(conv_bn(x, "stem"))
        b = 0
        while f"blocks.{b}.a.conv.weight" in w:
            kernel = w[f"blocks.{b}.a.conv.weight"]
            stride = 2 if kernel.shape[0] != kernel.shape[1] else 1
            y = conv_bn(L.ReLU()(conv_bn(x, f"blocks.{b}.a", stride)), f"blocks.{b}.b")
            if f"blocks.{b}.short.conv.weight" in w:
                x = conv_bn(x, f"blocks.{b}.short", stride)
            x = L.ReLU()(L.Add()([y, x]))
            b += 1
        x = L.GlobalAveragePooling2D()(x)
    net = keras.Model(inp, L.Activation("log_softmax")(dense(x, "out")), name=tag)
    for layer, weights in todo:
        layer.set_weights(weights)
    return net


def build_full(nets: list[keras.Model], flip: bool) -> keras.Model:
    inp = keras.Input((96, 96, 3), name="image")
    gray = L.Conv2D(1, 1, use_bias=False, name="to_gray")
    x = gray(inp)
    gray.set_weights([np.array([0.299, 0.587, 0.114], "float32").reshape(1, 1, 3, 1)])
    x = L.AveragePooling2D(2, name="to_48px")(x)
    x = L.Rescaling(1 / 64.0, offset=-127.5 / 64.0, name="normalize")(x)
    views = [x, keras.ops.flip(x, axis=2)] if flip else [x]
    outs = [net(v) for net in nets for v in views]
    x = L.Average(name="ensemble")(outs) if len(outs) > 1 else outs[0]
    logits = L.Dense(len(CLASS_KEYS), name="logits")
    out = L.Activation("softmax", dtype="float32", name="probs")(logits(x))
    k, b = np.zeros((7, len(CLASS_KEYS)), "float32"), np.full(len(CLASS_KEYS), -30.0, "float32")
    for i, key in enumerate(KEYS7):
        k[i, CLASS_KEYS.index(key)], b[CLASS_KEYS.index(key)] = 1.0, 0.0
    logits.set_weights([k, b])  # sigma (no photos) keeps bias -30: never predicted
    model = keras.Model(inp, out, name="emotion48")
    model.trainable = False
    return model


def main() -> None:
    from evaluation.evaluator import evaluate_model, predict_logits
    from models.registry import active_model_info, promote_run, update_summary
    from training.trainer import PRECROPPED_FACE_MARGIN, prepare_images

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--flip", action="store_true", help="average the face and its mirror image")
    ap.add_argument("--val-only", action="store_true", help="print validation accuracy and stop (no run is written)")
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args()

    split = read_json(ARTIFACTS_DIR / "splits.json")
    metas = [json.loads((Path(r) / "meta.json").read_text()) for r in a.runs]
    if any(m["fingerprint"] != split["fingerprint"] for m in metas):
        raise SystemExit("These weights were trained on a different dataset split - retrain them.")
    nets = [build_net(m["arch"], dict(np.load(Path(r) / "best.npz")), f"net{i + 1}_{m['arch']}") for i, (r, m) in enumerate(zip(a.runs, metas))]
    model = build_full(nets, a.flip)
    prep_args = (96, True, 0.25, "mediapipe", 0.5)
    val_items = [dict(r) for r in split["splits"]["validation"]]
    prepare_images(val_items, *prep_args)
    z, y = predict_logits(model, val_items, 96, 64)
    val_acc = float((z.argmax(1) == y).mean())
    print(f"validation accuracy {val_acc:.4f} (GPU, single nets: {[round(m['best_val_accuracy'], 4) for m in metas]}), {model.count_params():,} parameters")
    if a.val_only:
        return

    test_items = [dict(r) for r in split["splits"]["test"]]
    prep = prepare_images(test_items, *prep_args)
    arch = metas[0]["arch"] + "48" if len(metas) == 1 else "ensemble48"
    label = " + ".join({"vgg": "VGG-48", "resnet": "ResNet-48"}[m["arch"]] for m in metas) + " (GPU, from scratch)"
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{arch}"
    d = RUNS_DIR / run_id
    d.mkdir(parents=True)
    model.save(d / "model.keras")
    hist = json.loads((Path(a.runs[0]) / "history.json").read_text())
    write_json(d / "history.json", hist)
    summ = {k: v for k, v in split.items() if k not in ("splits", "group_assignment")}
    write_json(d / "config.json", {
        "architectures": [arch], "architecture": arch, "epochs": metas[0]["epochs"], "batch_size": metas[0]["batch"],
        "learning_rate": metas[0]["lr"], "optimizer": "sgd", "fine_tune_epochs": 0, "augmentation": True, "class_weights": False,
        "face_crop": True, "image_size": 96, "seed": metas[0]["seed"], "trained_classes": KEYS7, "color_mode": "grayscale",
        "face_margin": 0.25, "live_face_margin": PRECROPPED_FACE_MARGIN, "members": metas, "mirror_averaging": a.flip,
        "split": summ, "preprocessing": prep,
    })
    tot = split["totals"]
    secs = sum(sum(json.loads((Path(r) / "history.json").read_text())["seconds"]) for r in a.runs)
    best_i = int(np.argmax(hist["val_accuracy"]))
    update_summary(run_id, architecture=arch, architecture_label=label, status="running", started_at=now_iso(), params=int(model.count_params()),
                   dataset={"usable_images": sum(tot.values()), "participants": 0, "split_mode": split["mode"], "split_fingerprint": split["fingerprint"], **tot})
    ev = evaluate_model(d / "model.keras", val_items, test_items, 96, progress_cb=print)
    write_json(d / "evaluation.json", ev)
    m = ev["metrics"]
    update_summary(run_id, status="completed", finished_at=now_iso(), epochs_trained=len(hist["epoch"]), best_epoch=hist["epoch"][best_i],
                   best_val_accuracy=ev["validation_accuracy"], best_val_loss=round(min(hist["val_loss"]), 4),
                   final_train_accuracy=round(hist["accuracy"][-1], 4), duration_seconds=round(secs, 1), trainable_params=int(model.count_params()),
                   test_accuracy=m["accuracy"], test_macro_f1=m["macro"]["f1"], test_macro_precision=m["macro"]["precision"],
                   test_macro_recall=m["macro"]["recall"], evaluated_on=ev["evaluated_on"], temperature=ev["temperature"], n_eval=m["n"])
    print(f"{run_id}\ntest accuracy {m['accuracy']}, top-2 {m['top2_accuracy']}, macro {m['macro']}, T {ev['temperature']}, ECE {ev['calibration']['ece_after']}")
    print(m["classification_report"])
    if a.promote:
        cur = (active_model_info() or {}).get("best_val_accuracy") or 0
        if ev["validation_accuracy"] > cur:
            promote_run(run_id)
            print(f"promoted (validation {ev['validation_accuracy']} > {cur})")
        else:
            print(f"NOT promoted: validation {ev['validation_accuracy']} <= active {cur}")


if __name__ == "__main__":
    main()
