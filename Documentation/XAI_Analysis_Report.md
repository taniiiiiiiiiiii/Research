# Explainable AI (XAI) Implementation & Quantitative Evaluation Report

## 1. Methods Implemented & Architecture-Specific Target Layers
All three CAM methods were implemented from scratch in TensorFlow/Keras (`Source_Code/xai_engine.py`) and applied to `8` consistent independent test images (`3` correctly classified `infected`, `3` correctly classified `non-infected`, `1` misclassified `infected`, `1` misclassified `non-infected`) from distinct near-duplicate clusters:

| Architecture | Target Convolutional Layer | Output Spatial Shape |
|---|---|---|
| `densenet121` | `relu` (post-`conv5_block16_concat` + BN) | `(7, 7, 1024)` |
| `efficientnetv2b0` | `top_activation` | `(7, 7, 1280)` |
| `xception` | `block14_sepconv2_act` | `(7, 7, 2048)` |

- **Grad-CAM**: First-order spatial-average gradient weighting of target pre-sigmoid logit w.r.t. the target convolutional feature map.
- **Grad-CAM++**: Higher-order (`g1`, `g2`, `g3`) pixel-wise weighted combination using nested `tf.GradientTape`.
- **Score-CAM**: Gradient-free forward-pass perturbation over the top `128` channels (ranked by mean positive activation), softmax-weighted by target-class probability.

## 2. Quantitative XAI Evaluation Definitions
- **Deletion AUC** (10 steps, Gaussian-blurred baseline `21x21`, lower indicates sharper drop when top-attributed pixels are removed).
- **Insertion AUC** (10 steps, starting from Gaussian-blurred baseline, higher indicates faster confidence recovery when top-attributed pixels are inserted).
- **Top-20% Concentration**: Fraction of total positive CAM mass concentrated in the top 20% highest-scoring pixels.
- **Noise Robustness**: Pearson correlation between clean and Gaussian-noise-perturbed (`sigma=5.0` on `[0, 255]` scale) heatmaps (computed for gradient-based methods).

## 3. Overall & Per-Model Quantitative Results
### Overall Method Comparison (Averaged Across 3 Models x 8 Samples = 24 Runs/Method)
| XAI Method | Deletion AUC | Insertion AUC | Top-20% Concentration | Noise Robustness (r) | Mean Time / Image (s) |
|---|---:|---:|---:|---:|---:|
| **Grad-CAM** | 0.8642 | 0.9098 | 0.3195 | 0.9116 | 0.5737 |
| **Grad-CAM++** | 0.8673 | 0.8893 | 0.1566 | 0.8881 | 0.5987 |
| **Score-CAM** | 0.8684 | 0.9084 | 0.3409 | — | 7.0207 |

### Per-Architecture Breakdown
| Architecture | Method | Deletion AUC | Insertion AUC | Top-20% Concentration | Noise Robustness (r) | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `densenet121` | Grad-CAM | 0.8028 | 0.8827 | 0.3203 | 0.8955 | 0.8230 |
| `densenet121` | Grad-CAM++ | 0.8187 | 0.8808 | 0.1414 | 0.8623 | 0.8630 |
| `densenet121` | Score-CAM | 0.8192 | 0.8817 | 0.3161 | — | 8.9479 |
| `efficientnetv2b0` | Grad-CAM | 0.8855 | 0.9154 | 0.3760 | 0.9544 | 0.4605 |
| `efficientnetv2b0` | Grad-CAM++ | 0.8915 | 0.9557 | 0.2408 | 0.9439 | 0.5124 |
| `efficientnetv2b0` | Score-CAM | 0.8844 | 0.9650 | 0.3544 | — | 4.2940 |
| `xception` | Grad-CAM | 0.9043 | 0.9314 | 0.2621 | 0.8848 | 0.4375 |
| `xception` | Grad-CAM++ | 0.8918 | 0.8315 | 0.0876 | 0.8582 | 0.4208 |
| `xception` | Score-CAM | 0.9017 | 0.8784 | 0.3521 | — | 7.8201 |

## 4. Key Observations & Limitations
1. **Architecture-Specific Behavior**: `DenseNet121` exhibits the lowest Deletion AUC (`0.8028`–`0.8192`), whereas `EfficientNetV2B0` achieves the highest Insertion AUC (`0.9154`–`0.9650`) and highest noise robustness (`r = 0.9544` for Grad-CAM).
2. **Diffuse vs. Concentrated Maps**: `Grad-CAM++` produces substantially more diffuse maps (`top20_concentration = 0.1566`) than `Grad-CAM` (`0.3195`) and `Score-CAM` (`0.3409`), which aligns with its design for multi-region weighting.
3. **Computational Cost**: `Score-CAM` is ~12x slower (`7.02s/img`) than `Grad-CAM` (`0.57s/img`) and `Grad-CAM++` (`0.60s/img`) due to `128` forward passes per image.
4. **Clinical Caveat**: Saliency heatmaps indicate spatial regions influencing the network's internal decision score; without radiologist-annotated ovarian/follicle segmentation masks, heatmaps do not prove clinical correctness or validated diagnostic localization.
