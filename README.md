# PCOS Ultrasound Classification & Explainable AI (Research Corrected)

> **Status**: Active Research Pipeline — Initial milestone published (Dataset Audit, Leakage-Resistant Splits, Corrected Architecture Pipeline, Corrected Notebooks, and `EfficientNetV2B0` completed). Remaining models (`DenseNet121`, `Xception`, `ConvNeXt-Tiny`), XAI evaluations, and comparative analyses are being committed incrementally.

## 1. Research Overview
This repository contains the audited, leakage-resistant, and reproducible deep learning + Explainable AI (XAI) pipeline for binary Polycystic Ovary Syndrome (PCOS) classification from ovarian ultrasound images (`infected` vs. `non-infected`).

## 2. Key Audit Findings & Corrections
### Dataset Audit (`Dataset_Audit/`)
- **Original Dataset**: `11,784` images (`8,838` train, `2,946` test), `0` corrupted.
- **Exact Duplication**: Only `3,996` unique pixel SHA-256 hashes (`66.09%` exact copies). `552` exact-duplicate groups spanned `train/` and `test/`, and **`44.06%` (`1,298 / 2,946`)** of original test images had an exact pixel match in `train/`.
- **Near-Duplicates & Label Conflicts**: `3,269` strict near-duplicate clusters (`32x32` Pearson `r >= 0.985`, `MAE <= 10.0`), with `793` spanning `train/` and `test/`, and `35` clusters (`305` images) containing conflicting class labels.
- **Leakage-Resistant Splits (`SEED=42`)**: Excluded the `305` label-conflicting images and applied `StratifiedGroupKFold` grouped by `strict_cluster` and stratified by `label`:
  - **Train**: `8,038` images (`70.02%`) — `4,723` infected, `3,315` non-infected
  - **Validation**: `1,720` images (`14.98%`) — `1,012` infected, `708` non-infected
  - **Test**: `1,721` images (`14.99%`) — `1,011` infected, `710` non-infected
  - Verified `0` overlap across all splits on `file_sha256`, `pixel_sha256`, and `strict_cluster`.

### Model Corrections (`Source_Code/` & `Documentation/Model_Audit_Report.md`)
- Fixed missing ImageNet preprocessing in `Xception` (`[-1, 1]`) and `DenseNet121` (`[0, 1]` + ImageNet mean/std normalization).
- Eliminated test-as-validation leakage (`validation_data=test_ds`).
- Removed embedded augmentation layers from saved inference models; applied augmentation strictly to `train_ds`.
- Added balanced `class_weight` computed from `train_split.csv` only.
- Standardized two-stage transfer learning (frozen backbone -> top 30% unfrozen with `BatchNormalization` frozen).

## 3. Preliminary Results (Independent Test Set, `N=1,721`)
| Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `efficientnetv2b0` | 97.15% | 100.00% | 95.15% | 100.00% | 97.52% | 0.9976 | 0.9988 |
| `densenet121` | *In progress* | — | — | — | — | — | — |
| `xception` | *Pending* | — | — | — | — | — | — |
| `convnext_tiny` | *Pending* | — | — | — | — | — | — |

## 4. Repository Structure
- `Dataset_Audit/` — Audit summaries, conflict list, and leakage-resistant split manifests (`*.csv`, `*.json`).
- `Documentation/` — Detailed `Dataset_Audit_Report.md` and `Model_Audit_Report.md`.
- `Source_Code/` — Modular Python pipeline (`data_pipeline.py`, `model_factory.py`, `train_and_evaluate.py`, `xai_engine.py`, `run_xai_evaluation.py`, `comparative_analysis.py`).
- `Corrected_Notebooks/` — Clean Jupyter notebooks (`01_...`, `02_...`, `03_...`).
- `Evaluation_Results/`, `Confusion_Matrices/`, `Training_Graphs/`, `ROC_Curves/` — Evaluation metrics and plots.
- `XAI_Visualizations/` — Grad-CAM, Grad-CAM++, Score-CAM outputs (populated as XAI runs).
- `Comparative_Analysis/` — Cross-model and cross-XAI tables and figures.

## 5. Privacy & Model Weights
- Raw ultrasound images and `.keras` model weights are excluded via `.gitignore` to protect medical data and respect GitHub file size limits.
