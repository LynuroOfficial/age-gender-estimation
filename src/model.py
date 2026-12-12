"""Model definitions.

* ``baseline``  - the original CNN from the first version of the project
                  (5 x Conv/MaxPool -> GlobalMaxPooling -> Dense), kept for comparison.
* pretrained    - an ImageNet-pretrained backbone (transfer learning) with two heads.

All models are multi-task: one shared feature extractor and two outputs
    age    -> regression, 1 linear neuron (years)
    gender -> binary classification, 1 sigmoid neuron (P(female))

Every model receives raw pixels in [0, 255]; normalisation happens inside the
network so training and inference can never disagree about preprocessing.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

BACKBONES = ("baseline", "efficientnetb0", "mobilenetv3", "resnet50")


def is_grayscale(backbone: str) -> bool:
    return backbone == "baseline"


def _baseline_features(inputs):
    """Same convolutional body as the original notebook model."""
    x = layers.Rescaling(1.0 / 255)(inputs)
    for filters in (32, 64, 128, 256, 512):
        x = layers.Conv2D(filters, 3, activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)
    return layers.GlobalMaxPooling2D()(x), None


def _pretrained_features(inputs, backbone: str):
    shape = inputs.shape[1:]
    if backbone == "efficientnetb0":
        # EfficientNet contains its own rescaling/normalisation layers (expects 0-255)
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=shape)
        x = inputs
    elif backbone == "mobilenetv3":
        # MobileNetV3 also includes its preprocessing (include_preprocessing=True)
        base = tf.keras.applications.MobileNetV3Large(include_top=False, weights="imagenet", input_shape=shape)
        x = inputs
    elif backbone == "resnet50":
        # ResNet50V2 expects pixels in [-1, 1]
        base = tf.keras.applications.ResNet50V2(include_top=False, weights="imagenet", input_shape=shape)
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Choose from {BACKBONES}")

    base.trainable = False
    # training=False keeps BatchNorm layers in inference mode even after unfreezing,
    # which is the recommended way to fine-tune pretrained networks.
    x = base(x, training=False)
    return layers.GlobalAveragePooling2D()(x), base


def build_model(backbone: str, img_size: int = 224, dropout: float = 0.3, dense_units: int = 256):
    """Return (model, base). ``base`` is the pretrained backbone (None for baseline)."""
    channels = 1 if is_grayscale(backbone) else 3
    inputs = layers.Input(shape=(img_size, img_size, channels), name="image")

    if backbone == "baseline":
        features, base = _baseline_features(inputs)
    else:
        features, base = _pretrained_features(inputs, backbone)

    x = layers.Dropout(dropout)(features)

    age = layers.Dense(dense_units, activation="relu")(x)
    age = layers.Dropout(dropout)(age)
    age = layers.Dense(1, name="age")(age)

    gender = layers.Dense(dense_units // 2, activation="relu")(x)
    gender = layers.Dropout(dropout)(gender)
    gender = layers.Dense(1, activation="sigmoid", name="gender")(gender)

    model = tf.keras.Model(inputs, {"age": age, "gender": gender}, name=f"age_gender_{backbone}")
    return model, base


def unfreeze_top(base: tf.keras.Model, n_layers: int) -> None:
    """Make the last ``n_layers`` of the backbone trainable (BatchNorm stays frozen)."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, lr: float, age_weight: float = 1.0, gender_weight: float = 10.0) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss={
            # Huber = MSE for small errors, MAE for big ones -> robust to label noise
            "age": tf.keras.losses.Huber(delta=5.0),
            "gender": tf.keras.losses.BinaryCrossentropy(),
        },
        loss_weights={"age": age_weight, "gender": gender_weight},
        metrics={
            # MAE is the right metric for regression ("on average N years off");
            # the old notebook used 'accuracy', which is meaningless for a continuous target.
            "age": [tf.keras.metrics.MeanAbsoluteError(name="mae")],
            "gender": [tf.keras.metrics.BinaryAccuracy(name="acc")],
        },
    )
