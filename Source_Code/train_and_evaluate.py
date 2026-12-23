"""
Unified, reproducible two-stage training and evaluation script for PCOS classification.
Usage:
    python train_and_evaluate.py --arch efficientnetv2b0
    python train_and_evaluate.py --arch densenet121
    python train_and_evaluate.py --arch xception
    python train_and_evaluate.py --arch convnext_tiny
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_pipeline import (
    load_split_df,
    compute_train_class_weights,
    make_dataset,
    SEED,
)
from model_factory import build_model, unfreeze_top_backbone, SUPPORTED_MODELS

sns.set_style("whitegrid")

PCOS_DIR = Path(r"C:\Users\Tanisha\Desktop\PCOS")
OUT_ROOT = PCOS_DIR / "Research_Corrected"
MODEL_DIR = OUT_ROOT / "Trained_Models"
EVAL_DIR = OUT_ROOT / "Evaluation_Results"
CM_DIR = OUT_ROOT / "Confusion_Matrices"
GRAPH_DIR = OUT_ROOT / "Training_Graphs"
ROC_DIR = OUT_ROOT / "ROC_Curves"

for d in [MODEL_DIR, EVAL_DIR, CM_DIR, GRAPH_DIR, ROC_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def set_reproducibility(seed: int = SEED):
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def get_callbacks(ckpt_path: Path, patience: int = 3):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]


def plot_training_curves(h1_hist: dict, h2_hist: dict, arch: str, out_path: Path):
    acc = h1_hist["accuracy"] + h2_hist["accuracy"]
    val_acc = h1_hist["val_accuracy"] + h2_hist["val_accuracy"]
    loss = h1_hist["loss"] + h2_hist["loss"]
    val_loss = h1_hist["val_loss"] + h2_hist["val_loss"]
    s1_end = len(h1_hist["accuracy"])
    epochs = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, acc, "o-", label="Train Accuracy")
    axes[0].plot(epochs, val_acc, "s-", label="Val Accuracy")
    axes[0].axvline(s1_end + 0.5, color="gray", linestyle="--", label="Fine-tuning start")
    axes[0].set_title(f"{arch} - Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, loss, "o-", label="Train Loss")
    axes[1].plot(epochs, val_loss, "s-", label="Val Loss")
    axes[1].axvline(s1_end + 0.5, color="gray", linestyle="--", label="Fine-tuning start")
    axes[1].set_title(f"{arch} - Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, arch: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["non-infected (0)", "infected (1)"],
        yticklabels=["non-infected (0)", "infected (1)"],
        ax=ax,
    )
    ax.set_title(f"{arch} - Test Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y_true, y_prob, fpr, tpr, roc_auc, rec_curve, prec_curve, pr_auc, arch, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, color="darkorange", label=f"ROC (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color="navy", lw=1.5)
    axes[0].set_title(f"{arch} - ROC Curve", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rec_curve, prec_curve, lw=2, color="green", label=f"PR (AUC = {pr_auc:.4f})")
    axes[1].set_title(f"{arch} - Precision-Recall Curve", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    arch: str,
    batch_size: int = 32,
    epochs_s1: int = 6,
    epochs_s2: int = 6,
    lr_s1: float = 3e-4,
    lr_s2: float = 1e-5,
):
    set_reproducibility(SEED)
    print("=" * 70)
    print(f"TRAINING & EVALUATING: {arch.upper()}")
    print("=" * 70)

    train_df = load_split_df("train")
    val_df = load_split_df("val")
    test_df = load_split_df("test")
    class_weights = compute_train_class_weights(train_df)
    print(f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Train class weights (0=non-infected, 1=infected): {class_weights}")

    train_ds = make_dataset(train_df, batch_size=batch_size, training=True, seed=SEED)
    val_ds = make_dataset(val_df, batch_size=batch_size, training=False, seed=SEED)
    test_ds = make_dataset(test_df, batch_size=batch_size, training=False, seed=SEED)

    model, backbone = build_model(arch)
    ckpt_path = MODEL_DIR / f"{arch}_best.keras"

    metrics_list = [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
    ]

    # Stage 1: Frozen backbone
    print(f"\n[Stage 1] Training classifier head (backbone frozen, lr={lr_s1})...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_s1),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=metrics_list,
    )
    trainable_s1 = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    t0 = time.perf_counter()
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_s1,
        class_weight=class_weights,
        callbacks=get_callbacks(ckpt_path, patience=3),
        verbose=1,
    )

    # Load best Stage 1 checkpoint before Stage 2
    best_s1_val_loss = min(h1.history["val_loss"])
    model = keras.models.load_model(ckpt_path)
    # Re-locate backbone inside loaded model
    backbone = None
    for l in model.layers:
        if isinstance(l, keras.Model):
            backbone = l
            break

    # Stage 2: Fine-tuning top 30% of backbone (BN frozen)
    print(f"\n[Stage 2] Fine-tuning top 30% of backbone (BN frozen, lr={lr_s2})...")
    unfrozen_layers = unfreeze_top_backbone(backbone, unfreeze_fraction=0.30)
    print(f"Unfrozen backbone layers (excluding BN): {unfrozen_layers}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_s2),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    trainable_s2 = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    # Note: ModelCheckpoint saves only if val_loss improves over best_s1_val_loss!
    s2_ckpt = keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_loss",
        save_best_only=True,
        initial_value_threshold=best_s1_val_loss,
        verbose=1,
    )
    s2_callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        s2_ckpt,
    ]
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_s2,
        class_weight=class_weights,
        callbacks=s2_callbacks,
        verbose=1,
    )
    train_time_sec = time.perf_counter() - t0

    # Save training curves
    plot_training_curves(
        h1.history, h2.history, arch, GRAPH_DIR / f"{arch}_training_curves.png"
    )

    # Load final best model (selected strictly on val_loss)
    best_model = keras.models.load_model(ckpt_path)
    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    # Independent test evaluation (threshold = 0.50, positive class = 1 = infected)
    print(f"\n[Evaluation] Running independent test set evaluation ({len(test_df)} images)...")
    t_inf0 = time.perf_counter()
    y_prob = best_model.predict(test_ds, verbose=0).ravel()
    inf_time_sec = time.perf_counter() - t_inf0

    y_true = test_df["label"].to_numpy(dtype=int)
    y_pred = (y_prob >= 0.50).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = float(auc(fpr, tpr))
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = float(auc(rec_curve, prec_curve))

    cls_report = classification_report(
        y_true, y_pred, target_names=["non-infected", "infected"], output_dict=True
    )

    plot_confusion_matrix(cm, arch, CM_DIR / f"{arch}_cm.png")
    plot_roc_pr(
        y_true, y_prob, fpr, tpr, roc_auc, rec_curve, prec_curve, pr_auc, arch,
        ROC_DIR / f"{arch}_roc_pr.png",
    )

    pred_df = test_df[["rel_path", "filename", "orig_class", "label", "strict_cluster"]].copy()
    pred_df["y_prob"] = y_prob
    pred_df["y_pred"] = y_pred
    pred_df["correct"] = (pred_df["label"] == pred_df["y_pred"]).astype(int)
    pred_df.to_csv(EVAL_DIR / f"{arch}_test_predictions.csv", index=False)

    results = {
        "architecture": arch,
        "seed": SEED,
        "positive_class": "infected (1)",
        "decision_threshold": 0.50,
        "total_params": int(best_model.count_params()),
        "trainable_params_stage1": int(trainable_s1),
        "trainable_params_stage2": int(trainable_s2),
        "model_size_mb": round(model_size_mb, 2),
        "train_time_sec": round(train_time_sec, 2),
        "inference_time_total_sec": round(inf_time_sec, 3),
        "inference_time_ms_per_image": round(inf_time_sec / len(test_df) * 1000, 3),
        "epochs_stage1_ran": len(h1.history["loss"]),
        "epochs_stage2_ran": len(h2.history["loss"]),
        "best_val_loss": round(float(min(h1.history["val_loss"] + h2.history["val_loss"])), 4),
        "best_val_accuracy": round(float(max(h1.history["val_accuracy"] + h2.history["val_accuracy"])), 4),
        "test_accuracy": round(acc, 4),
        "test_precision": round(prec, 4),
        "test_recall_sensitivity": round(rec, 4),
        "test_specificity": round(spec, 4),
        "test_f1_score": round(f1, 4),
        "test_balanced_accuracy": round(bal_acc, 4),
        "test_roc_auc": round(roc_auc, 4),
        "test_pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": cls_report,
        "history_stage1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "history_stage2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
    }

    with open(EVAL_DIR / f"{arch}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n--- TEST RESULTS ---")
    print(f"Accuracy:          {acc*100:.2f}%")
    print(f"Precision:         {prec*100:.2f}%")
    print(f"Recall (Sens.):    {rec*100:.2f}%")
    print(f"Specificity:       {spec*100:.2f}%")
    print(f"F1-Score:          {f1*100:.2f}%")
    print(f"Balanced Acc.:     {bal_acc*100:.2f}%")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC:            {pr_auc:.4f}")
    print(f"Train time:        {train_time_sec:.1f}s | Inf time: {inf_time_sec:.2f}s ({inf_time_sec/len(test_df)*1000:.2f} ms/img)")
    print(f"Saved results to {EVAL_DIR / f'{arch}_metrics.json'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=list(SUPPORTED_MODELS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-s1", type=int, default=6)
    parser.add_argument("--epochs-s2", type=int, default=6)
    args = parser.parse_args()
    train_and_evaluate(
        arch=args.arch,
        batch_size=args.batch_size,
        epochs_s1=args.epochs_s1,
        epochs_s2=args.epochs_s2,
    )
