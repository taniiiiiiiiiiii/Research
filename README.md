# PCOS Ultrasound Classification & Explainable AI (Research Corrected)

> **Status**: Completed — Dataset Audit, Leakage-Resistant Splits, Corrected Multi-Architecture Training (`DenseNet121`, `EfficientNetV2B0`, `Xception`), Explainable AI (`Grad-CAM`, `Grad-CAM++`, `Score-CAM`), Quantitative XAI & Model Comparative Analysis, and Research Paper Materials.

## 1. Research Overview & Abstract
This repository provides an audited, leakage-resistant, and reproducible deep learning and Explainable AI (XAI) pipeline for binary Polycystic Ovary Syndrome (PCOS) classification from ovarian ultrasound images (`infected` vs. `non-infected`).

A forensic audit of the original `11,784`-image dataset revealed severe data leakage (`66.09%` exact duplicates, `44.06%` of original test images appearing identically in the training set, and `35` cross-class label-conflicting clusters). After removing the `305` label-conflicting images and constructing a leakage-resistant `70/15/15` stratified group split (`8,038` train / `1,720` validation / `1,721` test), three corrected transfer-learning architectures (`DenseNet121`, `EfficientNetV2B0`, `Xception`) were trained and evaluated alongside quantitative `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` analyses.

## 2. Dataset Audit & Leakage-Resistant Splitting (`Dataset_Audit/`)
- **Original Dataset**: `11,784` readable images (`8,838` train, `2,946` test), `0` corrupted.
- **Exact Duplication**: Only `3,996` unique pixel SHA-256 hashes; `552` exact-duplicate groups spanned `train/` and `test/` (`1,298 / 2,946 = 44.06%` test-in-train overlap).
- **Near-Duplicates & Label Conflicts**: `3,269` strict near-duplicate clusters (`32x32` Pearson `r >= 0.985`, `MAE <= 10.0`), with `793` spanning `train/` and `test/`, and `35` clusters (`305` images) carrying conflicting labels.
- **Corrected Splits (`SEED=42`, `StratifiedGroupKFold`)**:
  - **Train**: `8,038` (`70.02%`) — `4,723` infected, `3,315` non-infected
  - **Validation**: `1,720` (`14.98%`) — `1,012` infected, `708` non-infected
  - **Test**: `1,721` (`14.99%`) — `1,011` infected, `710` non-infected
  - Verified `0` overlap across all splits on `file_sha256`, `pixel_sha256`, and `strict_cluster`.

## 3. Experimental Methodology & Model Corrections
- Fixed missing ImageNet preprocessing in `Xception` (`[-1, 1]`) and `DenseNet121` (`[0, 1]` + ImageNet mean/std normalization).
- Eliminated test-as-validation leakage (`validation_data=test_ds`).
- Removed embedded augmentation layers from saved models; applied augmentation strictly to `train_ds`.
- Added balanced `class_weight` computed strictly from `train_split.csv`.
- Two-stage transfer learning: frozen backbone (`Adam lr=3e-4`) followed by top `30%` unfrozen with `BatchNormalization` layers frozen (`Adam lr=1e-5`), checkpointed on `val_loss`.
- Single-pass independent test evaluation (`N=1,721`, positive class = `infected (1)`, decision threshold = `0.50`).

## 4. Comparative Results (Independent Test Set, `N=1,721`)
| Model | Params | Size (MB) | Accuracy | Precision | Recall | Specificity | F1-Score | Bal. Acc. | ROC-AUC | PR-AUC | CPU Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`densenet121`** | 7,038,529 | 50.11 | **98.20%** | **100.00%** | **96.93%** | **100.00%** | **98.44%** | **98.47%** | **0.9987** | **0.9993** | 110.10 |
| **`efficientnetv2b0`** | 5,920,593 | 46.94 | 97.15% | 100.00% | 95.15% | 100.00% | 97.52% | 97.58% | 0.9976 | 0.9988 | **36.17** |
| **`xception`** | 20,863,529 | 160.46 | 96.75% | 99.38% | 95.05% | 99.15% | 97.17% | 97.10% | 0.9974 | 0.9987 | 56.56 |

## 5. Explainable AI Comparative Summary (`8` Consistent Test Samples x `3` Models)
| XAI Method | Mean Deletion AUC ↓ | Mean Insertion AUC ↑ | Mean Top-20% Concentration | Noise Robustness (r) ↑ | Mean Time (s/img) |
|---|---:|---:|---:|---:|---:|
| **Grad-CAM** | **0.8642** | **0.9098** | 0.3195 | **0.9116** | **0.5737** |
| **Grad-CAM++** | 0.8673 | 0.8893 | 0.1566 | 0.8881 | 0.5987 |
| **Score-CAM** | 0.8684 | 0.9084 | **0.3409** | — | 7.0207 |

## 6. Installation & Execution
```bash
pip install -r requirements.txt
# Train & evaluate any model
python Source_Code/train_and_evaluate.py --arch densenet121
# Run Grad-CAM, Grad-CAM++, Score-CAM + quantitative metrics
python Source_Code/run_xai_evaluation.py
# Generate comparative tables & plots
python Source_Code/comparative_analysis.py
```

## 7. Repository Structure
- `Dataset_Audit/` — Audit summaries, conflict list, and leakage-resistant split manifests (`*.csv`, `*.json`).
- `Documentation/` — `Dataset_Audit_Report.md`, `Model_Audit_Report.md`, `XAI_Analysis_Report.md`.
- `Source_Code/` — Modular Python pipeline (`data_pipeline.py`, `model_factory.py`, `train_and_evaluate.py`, `xai_engine.py`, `run_xai_evaluation.py`, `comparative_analysis.py`).
- `Corrected_Notebooks/` — Clean Jupyter notebooks (`01_...`, `02_...`, `03_...`).
- `Evaluation_Results/`, `Confusion_Matrices/`, `Training_Graphs/`, `ROC_Curves/` — Metrics, predictions, and plots.
- `XAI_Visualizations/` — `Grad_CAM/`, `Grad_CAM_Plus_Plus/`, `Score_CAM/`, `Cross_Model_Comparisons/`, and quantitative CSVs.
- `Comparative_Analysis/` — Cross-model and cross-XAI tables and figures.
- `Research_Paper_Materials/` — Manuscript draft sections (`Research_Paper_Manuscript_Draft.md`).

## 8. Limitations, Privacy & References
- **Limitations**: Patient-level IDs are unavailable in the source dataset (grouped by visual similarity clusters); `ConvNeXt-Tiny` retraining was omitted per scope decision; XAI heatmaps lack radiologist follicle segmentation ground truth.
- **Privacy & Weights**: Raw ultrasound images and `.keras` model weights are excluded via `.gitignore`.
- **Key References**: Chollet (2017) *Xception*; Huang et al. (2017) *DenseNet*; Tan & Le (2021) *EfficientNetV2*; Selvaraju et al. (2017) *Grad-CAM*; Chattopadhay et al. (2018) *Grad-CAM++*; Wang et al. (2020) *Score-CAM*.
