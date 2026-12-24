# Research Paper Preparation Material: Leakage-Resistant Deep Learning and Explainable AI for Ovarian Ultrasound PCOS Classification

---

## 1. Research Title Suggestions
1. *Auditing and Eliminating Data Leakage in Deep Learning-Based Polycystic Ovary Syndrome Ultrasound Classification: A Comparative Study with Explainable AI*
2. *Leakage-Resistant Transfer Learning and Quantitative Explainable AI Evaluation (Grad-CAM, Grad-CAM++, Score-CAM) for PCOS Detection in Ovarian Ultrasound*
3. *Beyond Inflated Metrics: Reproducible Multi-Architecture Benchmarking and Faithfulness Analysis for Ultrasound-Based PCOS Classification*

---

## 2. Abstract
Deep learning models for Polycystic Ovary Syndrome (PCOS) classification from ovarian ultrasound images frequently report near-perfect accuracy, yet dataset duplication, cross-split leakage, and improper validation practices can severely inflate performance estimates. In this study, we conducted a comprehensive forensic audit of an `11,784`-image PCOS ultrasound dataset (`8,838` train, `2,946` test) and discovered that `66.09%` of the dataset consisted of exact duplicates (only `3,996` unique pixel SHA-256 hashes), `44.06%` (`1,298 / 2,946`) of original test images had exact pixel-for-pixel matches in the training set, and `35` near-duplicate clusters (`305` images) carried conflicting class labels. After excluding label-conflicting clusters and constructing a leakage-resistant `70/15/15` stratified group split (`8,038` train, `1,720` validation, `1,721` test) with zero exact or near-duplicate overlap across splits, we corrected architecture-specific preprocessing and training pipelines across three transfer-learning models—`DenseNet121`, `EfficientNetV2B0`, and `Xception`—using a two-stage training protocol with training-only augmentation and balanced class weights. On the independent test set (`N=1,721`), `DenseNet121` achieved `98.20%` accuracy (`F1 = 98.44%`, `ROC-AUC = 0.9987`), `EfficientNetV2B0` achieved `97.15%` accuracy (`F1 = 97.52%`, `ROC-AUC = 0.9976`) with the lowest CPU inference latency (`36.17 ms/image`), and `Xception` achieved `96.75%` accuracy (`F1 = 97.17%`, `ROC-AUC = 0.9974`). Furthermore, we implemented and quantitatively evaluated `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` across all three architectures using deletion AUC, insertion AUC, energy concentration, and noise robustness, observing that `Grad-CAM` achieved the best overall deletion AUC (`0.8642`), insertion AUC (`0.9098`), and noise robustness (`r = 0.9116`) at `0.57 s/image`, while `Score-CAM` produced the most concentrated heatmaps (`0.3409`) at ~`12x` higher computational cost (`7.02 s/image`).

---

## 3. Research Objectives
1. Audit an existing PCOS ultrasound dataset and multi-model codebase for exact/near-duplicate leakage, label conflicts, preprocessing mismatches, and validation-test contamination.
2. Construct a reproducible, leakage-resistant `train/val/test` split grouped by visual similarity clusters.
3. Standardize and retrain `DenseNet121`, `EfficientNetV2B0`, and `Xception` under identical, methodologically sound experimental conditions.
4. Implement and quantitatively benchmark `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` across all three architectures on consistent correctly and incorrectly classified test images.

---

## 4. Research Gap
Existing ultrasound PCOS classification studies often evaluate convolutional neural networks on pre-split public folders without verifying whether augmented, resized, or identical copies span training and testing sets, or without separating validation from testing during hyperparameter tuning and checkpoint selection. Additionally, many XAI studies present qualitative heatmaps for a single architecture without quantitative faithfulness (deletion/insertion) or robustness comparisons across multiple architectures.

---

## 5. Methodology & Experimental Setup
- **Dataset Cleaning & Splitting**: `11,784` images audited via `SHA-256` (file & decoded RGB pixel) and `32x32` normalized grayscale Pearson correlation (`r >= 0.985`, `MAE <= 10.0`). Excluded `35` label-conflicting clusters (`305` images). Remaining `11,479` images (`3,234` clusters) split via `StratifiedGroupKFold(n_splits=20, random_state=42)` into `70.02%` train (`8,038`), `14.98%` validation (`1,720`), and `14.99%` test (`1,721`).
- **Preprocessing & Augmentation**: Input size `224x224x3` RGB. Architecture-specific ImageNet preprocessing applied inside each model (`Xception`: `[-1, 1]` rescaling; `DenseNet121`: `[0, 1]` + ImageNet mean/std normalization; `EfficientNetV2B0`: built-in rescaling/normalization). Training-only augmentation: horizontal flip, rotation (`0.08`), zoom (`0.10`), contrast (`0.10`).
- **Training Protocol**: Two-stage transfer learning with `SEED=42`, `batch_size=32`, balanced `class_weight` (`{0: 1.2124, 1: 0.8509}`), `BinaryCrossentropy` loss, `Adam` optimizer. Stage 1: frozen backbone (`lr=3e-4`, `3–6` epochs). Stage 2: top `30%` backbone unfrozen with `BatchNormalization` layers frozen (`lr=1e-5`, `3–6` epochs). Checkpoints selected strictly on `val_loss`.
- **Evaluation**: Single-pass evaluation on untouched `test` split (`N=1,721`, positive class = `infected (1)`, fixed decision threshold = `0.50`).

---

## 6. Dataset Description
| Split | Total | Infected (1) | Non-Infected (0) | Unique Pixel Hashes | Unique Clusters |
|---|---:|---:|---:|---:|---:|
| Train | 8,038 | 4,723 (58.76%) | 3,315 (41.24%) | 2,778 | 2,265 |
| Validation | 1,720 | 1,012 (58.84%) | 708 (41.16%) | 556 | 486 |
| Test | 1,721 | 1,011 (58.74%) | 710 (41.26%) | 589 | 483 |
| **Total Clean** | **11,479** | **6,746 (58.77%)** | **4,733 (41.23%)** | **3,923** | **3,234** |

---

## 7. Model Architecture Descriptions
1. **DenseNet121** (`7,038,529` params, `50.11 MB`): Densely connected convolutional blocks promoting feature reuse; target XAI layer `relu` (`7x7x1024`).
2. **EfficientNetV2B0** (`5,920,593` params, `46.94 MB`): Compound-scaled mobile inverted bottleneck & fused-MBConv architecture; target XAI layer `top_activation` (`7x7x1280`).
3. **Xception** (`20,863,529` params, `160.46 MB`): Depthwise separable convolutions with residual connections; target XAI layer `block14_sepconv2_act` (`7x7x2048`).

---

## 8. Results and Discussion
| Model | Accuracy | Precision | Recall | Specificity | F1-Score | Balanced Acc. | ROC-AUC | PR-AUC | CPU Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | **98.20%** | **100.00%** | **96.93%** | **100.00%** | **98.44%** | **98.47%** | **0.9987** | **0.9993** | 110.10 |
| `efficientnetv2b0` | 97.15% | 100.00% | 95.15% | 100.00% | 97.52% | 97.58% | 0.9976 | 0.9988 | **36.17** |
| `xception` | 96.75% | 99.38% | 95.05% | 99.15% | 97.17% | 97.10% | 0.9974 | 0.9987 | 56.56 |

- `DenseNet121` achieved the highest discriminative performance across all classification metrics (`0` false positives, `31` false negatives out of `1,721` test images), likely benefiting from multi-scale feature reuse across dense blocks.
- `EfficientNetV2B0` achieved the best accuracy-efficiency trade-off, running `3.04x` faster than `DenseNet121` on CPU (`36.17` vs. `110.10 ms/image`) with `0` false positives.

---

## 9. XAI Comparison
Across `8` consistent test images (`24` evaluations per method):
- **Grad-CAM**: Best overall Deletion AUC (`0.8642`), Insertion AUC (`0.9098`), and noise robustness (`r = 0.9116`) at `0.57 s/image`.
- **Grad-CAM++**: Lowest top-20% concentration (`0.1566`), producing broader, multi-region attribution maps at `0.60 s/image`.
- **Score-CAM**: Highest top-20% concentration (`0.3409`) and gradient-free stability, achieving the highest single-model Insertion AUC on `EfficientNetV2B0` (`0.9650`), but requiring `7.02 s/image` (~`12x` slower).

---

## 10. Limitations
1. **Absence of Patient-Level IDs**: Source filenames lack patient identifiers; grouping was performed by exact/near-duplicate visual clusters rather than patient IDs.
2. **CPU-Only Training Budget**: Due to lack of a CUDA GPU, `DenseNet121` and `Xception` were trained for `3+3` epochs (`EfficientNetV2B0` for `6+6`), and `ConvNeXt-Tiny` retraining was omitted per user scope decision.
3. **Lack of Ground-Truth Segmentation Masks**: XAI localization was evaluated via perturbation faithfulness (deletion/insertion) rather than IoU against radiologist-annotated follicle masks.

---

## 11. Conclusion and Future Scope
Eliminating data leakage and fixing preprocessing pipelines yielded reliable, reproducible benchmarks across `DenseNet121`, `EfficientNetV2B0`, and `Xception`. Future work should incorporate multi-center patient-grouped ultrasound cohorts, radiologist-annotated ovarian/follicular region masks for clinical localization validation, and probability calibration for clinical decision-support thresholds.

---

## 12. Verifiable References
1. Rotterdam ESHRE/ASRM-Sponsored PCOS Consensus Workshop Group (2004). Revised 2003 consensus on diagnostic criteria and long-term health risks related to polycystic ovary syndrome. *Fertility and Sterility*, 81(1), 19–25. https://doi.org/10.1016/j.fertnstert.2003.10.004
2. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4700–4708. https://doi.org/10.1109/CVPR.2017.243
3. Chollet, F. (2017). Xception: Deep Learning with Depthwise Separable Convolutions. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1251–1258. https://doi.org/10.1109/CVPR.2017.195
4. Tan, M., & Le, Q. (2021). EfficientNetV2: Smaller Models and Faster Training. *Proceedings of the 38th International Conference on Machine Learning (ICML)*, PMLR 139, 10096–10106. https://proceedings.mlr.press/v139/tan21a.html
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://doi.org/10.1109/ICCV.2017.74
6. Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018). Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks. *IEEE Winter Conference on Applications of Computer Vision (WACV)*, 839–847. https://doi.org/10.1109/WACV.2018.00097
7. Wang, H., Wang, Z., Du, M., Yang, F., Zhang, Z., Ding, S., Mardziel, P., & Hu, X. (2020). Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 24–25. https://doi.org/10.1109/CVPRW50498.2020.00020
