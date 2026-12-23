"""
Explainable AI (XAI) Engine for PCOS Ultrasound Classification:
  - Grad-CAM (Selvaraju et al., 2017)
  - Grad-CAM++ (Chattopadhay et al., 2018)
  - Score-CAM (Wang et al., 2020)

Includes quantitative faithfulness & robustness metrics:
  - Deletion AUC (lower is better)
  - Insertion AUC (higher is better)
  - Noise-perturbation robustness (Pearson correlation under Gaussian noise)
  - Energy concentration (top-20% heatmap mass)
"""

import time
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from model_factory import TARGET_CONV_LAYERS


def _split_model_at_target(model: keras.Model, arch: str):
    """
    Decompose a loaded Keras model into:
      - preprocess_fn(x): applies any rescaling/normalization before backbone
      - conv_extractor(pre_x): outputs target conv feature maps (B, H, W, C)
      - head_fn(conv_feat): outputs pre-sigmoid logit and sigmoid probability
    """
    target_layer_name = TARGET_CONV_LAYERS[arch]
    backbone = None
    pre_layers = []
    post_layers = []
    seen_backbone = False

    for layer in model.layers:
        if isinstance(layer, keras.Model):
            backbone = layer
            seen_backbone = True
        elif not seen_backbone:
            if not isinstance(layer, keras.layers.InputLayer):
                pre_layers.append(layer)
        else:
            post_layers.append(layer)

    if backbone is None:
        raise ValueError(f"Could not locate backbone submodel in {model.name}")

    target_layer = backbone.get_layer(target_layer_name)
    conv_extractor = keras.Model(
        inputs=backbone.input,
        outputs=target_layer.output,
        name=f"{arch}_conv_extractor",
    )

    # Check if there is a post-target layer inside backbone (e.g. ConvNeXtTiny layer_normalization)
    backbone_tail = []
    if target_layer.name != backbone.layers[-1].name:
        idx = [l.name for l in backbone.layers].index(target_layer.name)
        backbone_tail = backbone.layers[idx + 1 :]

    def preprocess_fn(x):
        out = x
        for l in pre_layers:
            out = l(out, training=False)
        return out

    def head_fn(feat):
        out = feat
        for l in backbone_tail:
            out = l(out, training=False)
        for l in post_layers:
            out = l(out, training=False)
        return out

    return preprocess_fn, conv_extractor, head_fn


def _prob_to_target_logit(prob: tf.Tensor, target_class: int) -> tf.Tensor:
    eps = 1e-6
    p = tf.clip_by_value(prob[0, 0], eps, 1.0 - eps)
    logit = tf.math.log(p / (1.0 - p))
    return logit if target_class == 1 else -logit


def _normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0.0)
    mx = float(cam.max())
    if mx > 1e-8:
        cam = cam / mx
    return cam.astype(np.float32)


def compute_gradcam(model: keras.Model, arch: str, img_tensor: np.ndarray, target_class: int = 1):
    preprocess_fn, conv_extractor, head_fn = _split_model_at_target(model, arch)
    x = tf.convert_to_tensor(img_tensor, dtype=tf.float32)
    pre_x = preprocess_fn(x)
    feat_maps = conv_extractor(pre_x, training=False)

    with tf.GradientTape() as tape:
        tape.watch(feat_maps)
        prob = head_fn(feat_maps)
        score = _prob_to_target_logit(prob, target_class)

    grads = tape.gradient(score, feat_maps)
    weights = tf.reduce_mean(grads, axis=(1, 2))[0]
    cam = tf.reduce_sum(feat_maps[0] * weights, axis=-1).numpy()
    return _normalize_cam(cam), float(prob[0, 0].numpy())


def compute_gradcam_pp(model: keras.Model, arch: str, img_tensor: np.ndarray, target_class: int = 1):
    preprocess_fn, conv_extractor, head_fn = _split_model_at_target(model, arch)
    x = tf.convert_to_tensor(img_tensor, dtype=tf.float32)
    pre_x = preprocess_fn(x)
    feat_maps = conv_extractor(pre_x, training=False)

    with tf.GradientTape() as t1:
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t3:
                t3.watch(feat_maps)
                t2.watch(feat_maps)
                t1.watch(feat_maps)
                prob = head_fn(feat_maps)
                score = _prob_to_target_logit(prob, target_class)
            g1 = t3.gradient(score, feat_maps)
        g2 = t2.gradient(g1, feat_maps)
    g3 = t1.gradient(g2, feat_maps)

    global_sum = tf.reduce_sum(feat_maps, axis=(1, 2), keepdims=True)
    alpha_num = g2
    alpha_denom = 2.0 * g2 + g3 * global_sum
    alpha_denom = tf.where(tf.abs(alpha_denom) > 1e-8, alpha_denom, tf.ones_like(alpha_denom))
    alphas = alpha_num / alpha_denom
    alpha_norm = tf.reduce_sum(alphas, axis=(1, 2), keepdims=True)
    alpha_norm = tf.where(tf.abs(alpha_norm) > 1e-8, alpha_norm, tf.ones_like(alpha_norm))
    alphas = alphas / alpha_norm

    weights = tf.reduce_sum(tf.maximum(g1, 0.0) * alphas, axis=(1, 2))[0]
    cam = tf.reduce_sum(feat_maps[0] * weights, axis=-1).numpy()
    return _normalize_cam(cam), float(prob[0, 0].numpy())


def compute_scorecam(
    model: keras.Model,
    arch: str,
    img_tensor: np.ndarray,
    target_class: int = 1,
    top_k: int = 128,
    batch_size: int = 32,
):
    preprocess_fn, conv_extractor, head_fn = _split_model_at_target(model, arch)
    x = tf.convert_to_tensor(img_tensor, dtype=tf.float32)
    pre_x = preprocess_fn(x)
    feat_maps = conv_extractor(pre_x, training=False)[0].numpy()  # (h, w, C)
    base_prob = float(head_fn(conv_extractor(pre_x, training=False))[0, 0].numpy())

    # Select top_k channels by mean positive activation
    ch_means = np.mean(np.maximum(feat_maps, 0.0), axis=(0, 1))
    n_ch = feat_maps.shape[-1]
    if top_k is not None and top_k < n_ch:
        ch_idx = np.argsort(ch_means)[::-1][:top_k]
    else:
        ch_idx = np.arange(n_ch)

    H, W = img_tensor.shape[1], img_tensor.shape[2]
    orig_img = img_tensor[0]  # (H, W, 3)

    masked_imgs = []
    valid_idx = []
    for idx in ch_idx:
        am = cv2.resize(feat_maps[..., idx], (W, H), interpolation=cv2.INTER_LINEAR)
        mn, mx = float(am.min()), float(am.max())
        if mx - mn <= 1e-8:
            continue
        am_norm = (am - mn) / (mx - mn)
        masked_imgs.append(orig_img * am_norm[..., None])
        valid_idx.append(idx)

    if not valid_idx:
        return np.zeros(feat_maps.shape[:2], dtype=np.float32), base_prob

    masked_batch = np.stack(masked_imgs, axis=0).astype(np.float32)
    probs = model.predict(masked_batch, batch_size=batch_size, verbose=0).ravel()
    target_probs = probs if target_class == 1 else (1.0 - probs)

    # Softmax over target class scores
    shifted = target_probs - np.max(target_probs)
    weights = np.exp(shifted)
    weights /= np.sum(weights)

    cam = np.zeros(feat_maps.shape[:2], dtype=np.float32)
    for w_i, idx in zip(weights, valid_idx):
        cam += float(w_i) * feat_maps[..., idx]

    return _normalize_cam(cam), base_prob


def evaluate_xai_metrics(
    model: keras.Model,
    img_tensor: np.ndarray,
    heatmap: np.ndarray,
    target_class: int = 1,
    steps: int = 10,
    cam_fn=None,
    arch: str = "",
):
    """
    Compute quantitative XAI faithfulness and robustness metrics:
      - Deletion AUC (lower is better)
      - Insertion AUC (higher is better)
      - Top-20% energy concentration
      - Gaussian noise robustness (if cam_fn provided)
    """
    H, W = img_tensor.shape[1], img_tensor.shape[2]
    hm_full = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_LINEAR)
    order = np.argsort(hm_full.ravel())[::-1]
    n_pixels = H * W

    blurred = cv2.GaussianBlur(img_tensor[0], (21, 21), 11.0)
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_imgs = []
    ins_imgs = []
    for frac in fractions:
        k = int(frac * n_pixels)
        mask_flat = np.zeros(n_pixels, dtype=np.float32)
        if k > 0:
            mask_flat[order[:k]] = 1.0
        mask = mask_flat.reshape(H, W, 1)
        # Deletion: replace top-k pixels with blurred baseline
        del_imgs.append(img_tensor[0] * (1.0 - mask) + blurred * mask)
        # Insertion: start from blurred baseline, insert top-k pixels
        ins_imgs.append(blurred * (1.0 - mask) + img_tensor[0] * mask)

    del_probs = model.predict(np.stack(del_imgs, axis=0), batch_size=16, verbose=0).ravel()
    ins_probs = model.predict(np.stack(ins_imgs, axis=0), batch_size=16, verbose=0).ravel()

    if target_class == 0:
        del_probs = 1.0 - del_probs
        ins_probs = 1.0 - ins_probs

    del_auc = float(np.trapezoid(del_probs, fractions) if hasattr(np, "trapezoid") else np.trapz(del_probs, fractions))
    ins_auc = float(np.trapezoid(ins_probs, fractions) if hasattr(np, "trapezoid") else np.trapz(ins_probs, fractions))

    # Top-20% energy concentration
    hm_flat = np.sort(hm_full.ravel())[::-1]
    total_mass = float(hm_flat.sum())
    top20_mass = float(hm_flat[: max(1, int(0.20 * n_pixels))].sum())
    concentration = top20_mass / total_mass if total_mass > 1e-8 else 0.0

    robustness_corr = np.nan
    if cam_fn is not None:
        rng = np.random.default_rng(42)
        noisy = np.clip(img_tensor + rng.normal(0.0, 5.0, size=img_tensor.shape), 0.0, 255.0).astype(np.float32)
        hm_noisy, _ = cam_fn(model, arch, noisy, target_class)
        a = heatmap.ravel()
        b = hm_noisy.ravel()
        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            robustness_corr = float(np.corrcoef(a, b)[0, 1])

    return {
        "deletion_auc": round(del_auc, 4),
        "insertion_auc": round(ins_auc, 4),
        "top20_concentration": round(concentration, 4),
        "noise_robustness_corr": round(robustness_corr, 4) if not np.isnan(robustness_corr) else None,
    }
