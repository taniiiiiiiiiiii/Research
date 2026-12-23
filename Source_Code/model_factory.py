"""
Model factory for all four PCOS ultrasound classification architectures:
  1. Xception
  2. DenseNet121
  3. EfficientNetV2B0
  4. ConvNeXtTiny

Every model accepts raw [0, 255] float32 RGB images of shape (224, 224, 3)
and applies its architecture-specific ImageNet preprocessing internally.
Data augmentation is NEVER embedded inside the model graph.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


SUPPORTED_MODELS = ("xception", "densenet121", "efficientnetv2b0", "convnext_tiny")

TARGET_CONV_LAYERS = {
    "xception": "block14_sepconv2_act",
    "densenet121": "relu",
    "efficientnetv2b0": "top_activation",
    "convnext_tiny": "convnext_tiny_stage_3_block_2_identity",
}


def build_model(
    arch: str,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
) -> tuple[keras.Model, keras.Model]:
    """
    Build a transfer-learning binary classifier with frozen backbone.
    Returns (full_model, backbone_model).
    """
    arch = arch.lower()
    if arch not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_MODELS}")

    inputs = keras.Input(shape=input_shape, name="input_image")

    if arch == "xception":
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="xception_rescale")(inputs)
        backbone = keras.applications.Xception(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    elif arch == "densenet121":
        x = layers.Rescaling(1.0 / 255.0, name="densenet_rescale")(inputs)
        x = layers.Normalization(
            mean=[0.485, 0.456, 0.406],
            variance=[0.229**2, 0.224**2, 0.225**2],
            name="densenet_imagenet_norm",
        )(x)
        backbone = keras.applications.DenseNet121(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    elif arch == "efficientnetv2b0":
        x = inputs
        backbone = keras.applications.EfficientNetV2B0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            include_preprocessing=True,
        )
    elif arch == "convnext_tiny":
        x = inputs
        backbone = keras.applications.ConvNeXtTiny(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            include_preprocessing=True,
        )

    backbone.trainable = False
    feat = backbone(x, training=False)
    pooled = layers.GlobalAveragePooling2D(name="global_average_pooling")(feat)
    dropped = layers.Dropout(dropout_rate, name="head_dropout")(pooled)
    outputs = layers.Dense(1, activation="sigmoid", name="pcos_probability")(dropped)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"PCOS_{arch}")
    return model, backbone


def unfreeze_top_backbone(backbone: keras.Model, unfreeze_fraction: float = 0.30) -> int:
    """
    Unfreeze the top fraction of backbone layers for Stage 2 fine-tuning,
    keeping all BatchNormalization layers frozen to preserve running statistics.
    Returns count of trainable layers in backbone.
    """
    backbone.trainable = True
    n_layers = len(backbone.layers)
    freeze_until = int(n_layers * (1.0 - unfreeze_fraction))

    for i, layer in enumerate(backbone.layers):
        if i < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return sum(1 for l in backbone.layers if l.trainable)
