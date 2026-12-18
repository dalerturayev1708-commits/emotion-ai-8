"""CNN architectures for 8-class facial-expression recognition.

All models take raw RGB pixels in [0, 255] with shape (H, W, 3) and perform
their own normalisation inside the graph, so training and live inference feed
exactly the same input. Every model ends with
    Dense(num_classes, name="logits") -> Softmax(name="probs")
which lets the evaluator read logits for temperature-scaling calibration.
Only built-in Keras layers are used, so saved .keras files load without any
custom objects.
"""
from __future__ import annotations

import logging

log = logging.getLogger("emotion.models")

ARCHITECTURES = {
    "custom_cnn": {
        "label": "EmotionNet CNN (custom)",
        "short": "Custom CNN",
        "description": "Our own CNN trained from scratch: 5 stages of separable convolutions with batch "
        "normalisation, residual shortcuts, dropout and global average pooling. Trained completely from scratch.",
        "transfer": False,
        "speed": "fast",
    },
    "mobilenetv2": {
        "label": "MobileNetV2 (transfer learning)",
        "short": "MobileNetV2",
        "description": "ImageNet-pretrained MobileNetV2 backbone with a new classification head. "
        "Phase 1 trains the head, phase 2 fine-tunes the top layers. Strong accuracy on small datasets, fast on CPU.",
        "transfer": True,
        "speed": "fast",
        "fine_tune_layers": 40,
    },
    "efficientnetb0": {
        "label": "EfficientNetB0 (transfer learning)",
        "short": "EfficientNetB0",
        "description": "ImageNet-pretrained EfficientNetB0 backbone. Usually the most accurate, "
        "but noticeably slower to train on a CPU.",
        "transfer": True,
        "speed": "slow",
        "fine_tune_layers": 50,
    },
}


def _head(x, num_classes: int, dropout: float, layers, regularizers, units: int = 256):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout_1")(x)
    x = layers.Dense(units, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout, name="head_dropout_2")(x)
    logits = layers.Dense(num_classes, name="logits")(x)
    return layers.Activation("softmax", dtype="float32", name="probs")(logits)


def build_custom_cnn(num_classes: int, image_size: int, dropout: float = 0.4):
    import keras
    from keras import layers, regularizers

    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="normalize")(inputs)

    # Stem: strided conv keeps the 224x224 input affordable on a CPU.
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    for i, filters in enumerate((64, 128, 192, 256, 384), start=1):
        shortcut = layers.Conv2D(filters, 1, strides=2, padding="same", use_bias=False, name=f"b{i}_shortcut")(x)
        shortcut = layers.BatchNormalization(name=f"b{i}_shortcut_bn")(shortcut)
        y = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, name=f"b{i}_sep1")(x)
        y = layers.BatchNormalization(name=f"b{i}_bn1")(y)
        y = layers.Activation("relu", name=f"b{i}_relu1")(y)
        y = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, name=f"b{i}_sep2")(y)
        y = layers.BatchNormalization(name=f"b{i}_bn2")(y)
        y = layers.MaxPooling2D(3, strides=2, padding="same", name=f"b{i}_pool")(y)
        x = layers.Add(name=f"b{i}_add")([y, shortcut])
        x = layers.Activation("relu", name=f"b{i}_relu_out")(x)
        x = layers.SpatialDropout2D(0.05 * i, name=f"b{i}_sdrop")(x)

    outputs = _head(x, num_classes, dropout, layers, regularizers)
    return keras.Model(inputs, outputs, name="emotionnet_cnn"), None


def _pretrained(builder, image_size: int, notes: list[str]):
    try:
        return builder(include_top=False, weights="imagenet", input_shape=(image_size, image_size, 3))
    except Exception as exc:  # offline: no way to fetch ImageNet weights
        notes.append(f"ImageNet weights unavailable ({exc.__class__.__name__}); training the backbone from scratch.")
        log.warning("ImageNet weights unavailable: %s", exc)
        return builder(include_top=False, weights=None, input_shape=(image_size, image_size, 3))


def build_mobilenetv2(num_classes: int, image_size: int, dropout: float = 0.3, notes: list[str] | None = None):
    import keras
    from keras import layers, regularizers

    notes = notes if notes is not None else []
    base = _pretrained(keras.applications.MobileNetV2, image_size, notes)
    base.trainable = False
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalize")(inputs)  # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)  # keep BatchNorm in inference mode, also while fine-tuning
    outputs = _head(x, num_classes, dropout, layers, regularizers, units=192)
    return keras.Model(inputs, outputs, name="mobilenetv2_emotion"), base


def build_efficientnetb0(num_classes: int, image_size: int, dropout: float = 0.3, notes: list[str] | None = None):
    import keras
    from keras import layers, regularizers

    notes = notes if notes is not None else []
    base = _pretrained(keras.applications.EfficientNetB0, image_size, notes)  # includes its own rescaling
    base.trainable = False
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = base(inputs, training=False)
    outputs = _head(x, num_classes, dropout, layers, regularizers, units=192)
    return keras.Model(inputs, outputs, name="efficientnetb0_emotion"), base


def build_model(arch: str, num_classes: int, image_size: int, notes: list[str] | None = None):
    if arch == "custom_cnn":
        return build_custom_cnn(num_classes, image_size)
    if arch == "mobilenetv2":
        return build_mobilenetv2(num_classes, image_size, notes=notes)
    if arch == "efficientnetb0":
        return build_efficientnetb0(num_classes, image_size, notes=notes)
    raise ValueError(f"Unknown architecture '{arch}'. Choose from: {', '.join(ARCHITECTURES)}")


def unfreeze_top(base, n_layers: int) -> int:
    """Unfreeze the last ``n_layers`` of a backbone (BatchNorm layers stay frozen)."""
    from keras import layers

    base.trainable = True
    cutoff = max(0, len(base.layers) - n_layers)
    count = 0
    for i, layer in enumerate(base.layers):
        trainable = i >= cutoff and not isinstance(layer, layers.BatchNormalization)
        layer.trainable = trainable
        count += int(trainable)
    return count
