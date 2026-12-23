"""
Run Grad-CAM, Grad-CAM++, and Score-CAM across all 4 trained models on consistent
test ultrasound images (correctly classified + misclassified), and compute
quantitative XAI faithfulness, localization concentration, and robustness metrics.
"""

import os
import sys
import time
import json
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_factory import SUPPORTED_MODELS
from xai_engine import (
    compute_gradcam,
    compute_gradcam_pp,
    compute_scorecam,
    evaluate_xai_metrics,
)

PCOS_DIR = Path(r"C:\Users\Tanisha\Desktop\PCOS")
OUT_ROOT = PCOS_DIR / "Research_Corrected"
MODEL_DIR = OUT_ROOT / "Trained_Models"
EVAL_DIR = OUT_ROOT / "Evaluation_Results"
AUDIT_DIR = OUT_ROOT / "Dataset_Audit"
XAI_DIR = OUT_ROOT / "XAI_Visualizations"

GC_DIR = XAI_DIR / "Grad_CAM"
GCPP_DIR = XAI_DIR / "Grad_CAM_Plus_Plus"
SC_DIR = XAI_DIR / "Score_CAM"
CROSS_DIR = XAI_DIR / "Cross_Model_Comparisons"

for d in [GC_DIR, GCPP_DIR, SC_DIR, CROSS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_image_224(rel_path: str) -> tuple[np.ndarray, np.ndarray]:
    full = str(PCOS_DIR / rel_path)
    img = keras.utils.load_img(full, target_size=(224, 224))
    arr = keras.utils.img_to_array(img).astype(np.float32)  # [0, 255]
    return np.expand_dims(arr, axis=0), arr.astype(np.uint8)


def make_overlay(orig_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    h, w = orig_uint8.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.uint8(255 * np.clip(hm_resized, 0.0, 1.0))
    cmap = plt.get_cmap("jet")(np.arange(256))[:, :3]
    hm_rgb = np.uint8(255 * cmap[hm_u8])
    return cv2.addWeighted(orig_uint8, 1.0 - alpha, hm_rgb, alpha, 0)


def save_single_xai(orig_uint8, heatmap, title, pred_label, conf, out_path: Path):
    overlay = make_overlay(orig_uint8, heatmap)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_uint8)
    axes[0].set_title("Original Ultrasound")
    axes[0].axis("off")

    axes[1].imshow(cv2.resize(heatmap, (224, 224)), cmap="jet")
    axes[1].set_title(f"{title} Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"{title}\nPred: {pred_label} ({conf*100:.1f}%)", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def select_consistent_samples(available_arches: list[str]) -> pd.DataFrame:
    """
    Select 8 consistent test images from distinct near-duplicate clusters:
      - 3 infected correctly classified by all models
      - 3 non-infected correctly classified by all models
      - 2 misclassified / disagreement cases (1 infected missed, 1 non-infected false positive)
    """
    test_df = pd.read_csv(AUDIT_DIR / "test_split.csv")
    merged = test_df[["rel_path", "filename", "orig_class", "label", "strict_cluster"]].copy()

    for arch in available_arches:
        pred_path = EVAL_DIR / f"{arch}_test_predictions.csv"
        pdf = pd.read_csv(pred_path)
        merged[f"{arch}_prob"] = pdf["y_prob"]
        merged[f"{arch}_pred"] = pdf["y_pred"]
        merged[f"{arch}_correct"] = pdf["correct"]

    correct_cols = [f"{a}_correct" for a in available_arches]
    merged["num_correct"] = merged[correct_cols].sum(axis=1)

    # Deduplicate by strict_cluster so every selected sample is visually distinct
    merged_uniq = merged.drop_duplicates("strict_cluster").copy()

    all_ok = merged_uniq[merged_uniq["num_correct"] == len(available_arches)]
    inf_ok = all_ok[all_ok["label"] == 1].head(3).copy()
    inf_ok["sample_role"] = "correct_infected"

    ninf_ok = all_ok[all_ok["label"] == 0].head(3).copy()
    ninf_ok["sample_role"] = "correct_non_infected"

    mis = merged_uniq[merged_uniq["num_correct"] < len(available_arches)].sort_values("num_correct")
    mis_inf = mis[mis["label"] == 1].head(1).copy()
    mis_inf["sample_role"] = "misclassified_infected"
    mis_ninf = mis[mis["label"] == 0].head(1).copy()
    mis_ninf["sample_role"] = "misclassified_non_infected"

    selected = pd.concat([inf_ok, ninf_ok, mis_inf, mis_ninf], ignore_index=True)
    selected["sample_id"] = [f"sample_{i+1:02d}_{r}" for i, r in enumerate(selected["sample_role"])]
    selected.to_csv(XAI_DIR / "selected_xai_samples.csv", index=False)
    print(f"Selected {len(selected)} consistent test samples for XAI:")
    print(selected[["sample_id", "filename", "orig_class", "num_correct"]])
    return selected


def run_xai():
    available = [a for a in SUPPORTED_MODELS if (MODEL_DIR / f"{a}_best.keras").exists()]
    if not available:
        raise RuntimeError("No trained models found in Trained_Models/")
    print(f"Running XAI for models: {available}")

    samples = select_consistent_samples(available)
    models = {a: keras.models.load_model(MODEL_DIR / f"{a}_best.keras") for a in available}

    methods = [
        ("Grad-CAM", compute_gradcam, GC_DIR),
        ("Grad-CAM++", compute_gradcam_pp, GCPP_DIR),
        ("Score-CAM", compute_scorecam, SC_DIR),
    ]

    quant_rows = []
    # Store overlays for cross-model grids: heatmaps[sample_id][arch][method] = (overlay, pred_str, conf)
    grid_store = {sid: {} for sid in samples["sample_id"]}

    for _, row in samples.iterrows():
        sid = row["sample_id"]
        rel_path = row["rel_path"]
        true_lbl = int(row["label"])
        true_cls = row["orig_class"]
        img_tensor, orig_u8 = load_image_224(rel_path)

        for arch in available:
            model = models[arch]
            grid_store[sid][arch] = {}

            for m_name, m_fn, m_dir in methods:
                t0 = time.perf_counter()
                if m_name == "Score-CAM":
                    hm, prob = m_fn(model, arch, img_tensor, target_class=1, top_k=128, batch_size=32)
                else:
                    hm, prob = m_fn(model, arch, img_tensor, target_class=1)
                elapsed = time.perf_counter() - t0

                pred_cls = "infected" if prob >= 0.50 else "non-infected"
                conf = prob if prob >= 0.50 else (1.0 - prob)

                # Save individual visualization
                save_single_xai(
                    orig_u8,
                    hm,
                    f"{arch} | {m_name}",
                    pred_cls,
                    conf,
                    m_dir / f"{arch}_{sid}.png",
                )

                # Quantitative metrics (evaluated w.r.t. target_class=1 for infected score, or predicted class)
                eval_target = 1 if prob >= 0.50 else 0
                if eval_target == 0 and m_name != "Score-CAM":
                    hm_eval, _ = m_fn(model, arch, img_tensor, target_class=0)
                elif eval_target == 0 and m_name == "Score-CAM":
                    hm_eval, _ = m_fn(model, arch, img_tensor, target_class=0, top_k=128, batch_size=32)
                else:
                    hm_eval = hm

                q = evaluate_xai_metrics(
                    model,
                    img_tensor,
                    hm_eval,
                    target_class=eval_target,
                    steps=10,
                    cam_fn=(None if m_name == "Score-CAM" else m_fn),
                    arch=arch,
                )

                quant_rows.append({
                    "sample_id": sid,
                    "sample_role": row["sample_role"],
                    "true_class": true_cls,
                    "architecture": arch,
                    "xai_method": m_name,
                    "pred_class": pred_cls,
                    "pred_prob_infected": round(prob, 4),
                    "correct": int((prob >= 0.50) == (true_lbl == 1)),
                    "compute_time_sec": round(elapsed, 3),
                    **q,
                })

                grid_store[sid][arch][m_name] = (make_overlay(orig_u8, hm), pred_cls, conf)
                print(f"  [{sid}] {arch} | {m_name}: time={elapsed:.2f}s, del={q['deletion_auc']}, ins={q['insertion_auc']}")

        # Generate cross-model comparison grid for this sample
        n_m = len(available)
        fig, axes = plt.subplots(n_m, 4, figsize=(15, 3.6 * n_m))
        if n_m == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, arch in enumerate(available):
            axes[r_idx, 0].imshow(orig_u8)
            axes[r_idx, 0].set_ylabel(arch, fontsize=11, fontweight="bold")
            if r_idx == 0:
                axes[r_idx, 0].set_title("Original", fontweight="bold")
            axes[r_idx, 0].set_xticks([]); axes[r_idx, 0].set_yticks([])

            for c_idx, m_name in enumerate(["Grad-CAM", "Grad-CAM++", "Score-CAM"], start=1):
                ov, p_cls, c_val = grid_store[sid][arch][m_name]
                axes[r_idx, c_idx].imshow(ov)
                if r_idx == 0:
                    axes[r_idx, c_idx].set_title(m_name, fontweight="bold")
                axes[r_idx, c_idx].set_xlabel(f"Pred: {p_cls} ({c_val*100:.1f}%)", fontsize=9)
                axes[r_idx, c_idx].set_xticks([]); axes[r_idx, c_idx].set_yticks([])

        fig.suptitle(f"Cross-Model XAI Comparison: {sid} (True: {true_cls})", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(CROSS_DIR / f"cross_model_{sid}.png", dpi=150)
        plt.close(fig)

    qdf = pd.DataFrame(quant_rows)
    qdf.to_csv(XAI_DIR / "xai_quantitative_metrics.csv", index=False)

    summary = (
        qdf.groupby(["architecture", "xai_method"])[
            ["deletion_auc", "insertion_auc", "top20_concentration", "noise_robustness_corr", "compute_time_sec"]
        ]
        .mean()
        .round(4)
        .reset_index()
    )
    summary.to_csv(XAI_DIR / "xai_quantitative_summary.csv", index=False)
    print("\n=== XAI QUANTITATIVE SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_xai()
