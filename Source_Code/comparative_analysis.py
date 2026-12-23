"""
Generate comparative tables and publication-quality figures across all models
and XAI methods in Research_Corrected/Comparative_Analysis/.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

sns.set_style("whitegrid")

PCOS_DIR = Path(r"C:\Users\Tanisha\Desktop\PCOS")
OUT_ROOT = PCOS_DIR / "Research_Corrected"
EVAL_DIR = OUT_ROOT / "Evaluation_Results"
XAI_DIR = OUT_ROOT / "XAI_Visualizations"
COMP_DIR = OUT_ROOT / "Comparative_Analysis"
COMP_DIR.mkdir(parents=True, exist_ok=True)


def run_comparative_analysis():
    metric_files = sorted(EVAL_DIR.glob("*_metrics.json"))
    if not metric_files:
        raise RuntimeError("No metrics JSON files found in Evaluation_Results/")

    rows = []
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            d = json.load(f)
        rows.append({
            "Model": d["architecture"],
            "Total_Params": d["total_params"],
            "Model_Size_MB": d["model_size_mb"],
            "Accuracy": d["test_accuracy"],
            "Precision": d["test_precision"],
            "Recall_Sensitivity": d["test_recall_sensitivity"],
            "Specificity": d["test_specificity"],
            "F1_Score": d["test_f1_score"],
            "Balanced_Accuracy": d["test_balanced_accuracy"],
            "ROC_AUC": d["test_roc_auc"],
            "PR_AUC": d["test_pr_auc"],
            "Train_Time_Sec": d["train_time_sec"],
            "Inference_ms_per_img": d["inference_time_ms_per_image"],
        })

    mdf = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    mdf.to_csv(COMP_DIR / "model_comparison_table.csv", index=False)
    print("=== MODEL COMPARISON TABLE ===")
    print(mdf.to_string(index=False))

    # 1. Bar chart of key classification metrics
    metrics_to_plot = ["Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1_Score", "ROC_AUC"]
    melted = mdf.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")
    plt.figure(figsize=(12, 5.5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0.5, 1.02)
    plt.title("Independent Test Set Performance Across Architectures", fontweight="bold")
    plt.ylabel("Score")
    plt.xticks(rotation=15)
    plt.legend(title="Architecture", loc="lower right")
    plt.tight_layout()
    plt.savefig(COMP_DIR / "model_performance_comparison.png", dpi=150)
    plt.close()

    # 2. Combined ROC curve across all models
    plt.figure(figsize=(7, 6))
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            d = json.load(f)
        arch = d["architecture"]
        pdf = pd.read_csv(EVAL_DIR / f"{arch}_test_predictions.csv")
        fpr, tpr, _ = roc_curve(pdf["label"], pdf["y_prob"])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{arch} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC = 0.50)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("ROC Curves Comparison (Independent Test Set)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(COMP_DIR / "roc_comparison_all_models.png", dpi=150)
    plt.close()

    # 3. Efficiency vs Accuracy scatter
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for _, r in mdf.iterrows():
        ax.scatter(r["Inference_ms_per_img"], r["F1_Score"], s=r["Model_Size_MB"] * 4, alpha=0.75)
        ax.annotate(
            f"{r['Model']}\n({r['Model_Size_MB']:.1f} MB)",
            (r["Inference_ms_per_img"], r["F1_Score"]),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=9,
        )
    ax.set_xlabel("CPU Inference Latency (ms / image)")
    ax.set_ylabel("Test F1-Score")
    ax.set_title("Model Efficiency vs. F1-Score (Bubble Size = Model Size MB)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(COMP_DIR / "efficiency_vs_f1.png", dpi=150)
    plt.close()

    # 4. XAI Comparison if available
    xai_sum_path = XAI_DIR / "xai_quantitative_summary.csv"
    if xai_sum_path.exists():
        xdf = pd.read_csv(xai_sum_path)
        xdf.to_csv(COMP_DIR / "xai_comparison_table.csv", index=False)

        method_agg = (
            xdf.groupby("xai_method")[
                ["deletion_auc", "insertion_auc", "top20_concentration", "noise_robustness_corr", "compute_time_sec"]
            ]
            .mean()
            .round(4)
            .reset_index()
        )
        method_agg.to_csv(COMP_DIR / "xai_method_overall_summary.csv", index=False)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.barplot(data=xdf, x="architecture", y="deletion_auc", hue="xai_method", ax=axes[0])
        axes[0].set_title("Deletion AUC (Lower = More Faithful)", fontweight="bold")
        axes[0].set_ylabel("Deletion AUC")
        axes[0].tick_params(axis="x", rotation=15)

        sns.barplot(data=xdf, x="architecture", y="insertion_auc", hue="xai_method", ax=axes[1])
        axes[1].set_title("Insertion AUC (Higher = More Faithful)", fontweight="bold")
        axes[1].set_ylabel("Insertion AUC")
        axes[1].tick_params(axis="x", rotation=15)

        plt.tight_layout()
        plt.savefig(COMP_DIR / "xai_faithfulness_comparison.png", dpi=150)
        plt.close()

    print(f"\nComparative analysis saved to {COMP_DIR}")


if __name__ == "__main__":
    run_comparative_analysis()
