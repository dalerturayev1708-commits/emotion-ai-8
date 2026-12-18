"""Streaming tf.data input pipelines (files are read lazily, batch by batch).

Augmentation is written with plain TensorFlow image ops instead of Keras
random layers (whose variable-based RNG state is fragile inside tf.data) and
runs per image in parallel on the CPU input workers.
"""
from __future__ import annotations

import math
import os

from utils.config import CLASS_KEYS

AUG = {
    "rotation_deg": 10.0,   # +/- degrees
    "zoom_in": 0.12,        # up to 12% zoom-in
    "shift": 0.06,          # extra room for random shifts
    "brightness": 0.15,     # +/- fraction of full range
    "contrast": (0.8, 1.2),
    "saturation": (0.8, 1.2),
}


def augment_image(x, image_size: int):
    """x: float32 [H, W, 3] in [0, 255] -> augmented image in [0, 255].

    Augmentation is applied per image (before batching); batch-level image
    ops inside tf.data crashed TensorFlow 2.22 on Windows during model.fit.
    """
    import tensorflow as tf

    size = image_size
    # 1. Horizontal flip (expressions are left/right symmetric enough).
    x = tf.image.random_flip_left_right(x)

    # 2. Small rotation about the centre with reflect padding.
    ang = tf.random.uniform([1], -1.0, 1.0) * (AUG["rotation_deg"] * math.pi / 180.0)
    cos, sin = tf.cos(ang), tf.sin(ang)
    c = (size - 1) / 2.0
    zero = tf.zeros_like(ang)
    transform = tf.stack([cos, -sin, c - cos * c + sin * c, sin, cos, c - sin * c - cos * c, zero, zero], axis=1)
    x = tf.raw_ops.ImageProjectiveTransformV3(
        images=x[None], transforms=transform, output_shape=[size, size], fill_value=0.0,
        interpolation="BILINEAR", fill_mode="REFLECT",
    )[0]

    # 3. Random zoom-in + shift: upscale by up to (zoom + shift), then random-crop back.
    max_side = int(round(size * (1.0 + AUG["zoom_in"] + AUG["shift"])))
    side = tf.random.uniform([], size, max_side + 1, dtype=tf.int32)
    x = tf.image.resize(x, tf.stack([side, side]))
    x = tf.image.random_crop(x, [size, size, 3])

    # 4. Photometric jitter (done in [0, 1]).
    x = x / 255.0
    x = tf.image.random_brightness(x, AUG["brightness"])
    x = tf.image.random_contrast(x, *AUG["contrast"])
    x = tf.image.random_saturation(tf.clip_by_value(x, 0.0, 1.0), *AUG["saturation"])
    x = tf.clip_by_value(x, 0.0, 1.0) * 255.0
    x.set_shape((size, size, 3))
    return x


def make_dataset(items: list[dict], image_size: int, batch_size: int, training: bool, augment: bool = True, seed: int = 42):
    """Dataset of (image float32 [0,255], sparse label) built from cached face crops."""
    import tensorflow as tf

    paths = [it["cached_path"] for it in items]
    labels = [CLASS_KEYS.index(it["label"]) for it in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=max(len(paths), 1), seed=seed, reshuffle_each_iteration=True)

    def load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (image_size, image_size), antialias=True)
        img.set_shape((image_size, image_size, 3))
        return tf.cast(img, tf.float32), label

    # Bounded parallelism + a RAM budget keep memory predictable on laptops.
    workers = max(1, min(4, (os.cpu_count() or 2) // 2))
    ds = ds.map(load, num_parallel_calls=workers)
    if training and augment:
        ds = ds.map(lambda x, y: (augment_image(x, image_size), y), num_parallel_calls=workers)
    ds = ds.batch(batch_size).prefetch(2)
    options = tf.data.Options()
    options.autotune.ram_budget = 1 << 30  # 1 GiB
    return ds.with_options(options)
