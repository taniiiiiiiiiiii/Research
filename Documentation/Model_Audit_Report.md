# Deep Learning Model Audit & Correction Report

## 1. Inventory of Original Models Discovered
1. **Xception** (`best_xception_model.keras`, `best_xception_pcos.keras`, `PCOS_Xception*.ipynb`)
2. **ConvNeXt-Tiny** (`models/best_convnexttiny_pcos.keras`, `train_convnext_pcos.py`, `PCOS_ConvNeXt_Tiny*.ipynb`)
3. **DenseNet121** (`best_densenet121_pcos.keras`)
4. **EfficientNetV2B0** (`models/best_efficientnetv2b0.keras`, `models/final_efficientnetv2b0.keras`)

## 2. Methodological & Implementation Bugs Identified
| Architecture | Critical Issues Identified in Original Project |
|---|---|
| **Xception** | (1) **Missing preprocessing**: `best_xception_pcos.keras` and `best_xception_model.keras` fed raw `[0, 255]` pixels directly into Xception without `[-1, 1]` rescaling (`xception.preprocess_input`). (2) **Test-as-validation leakage**: `PCOS_Xception.ipynb` and `PCOS_Xception_XAI_Research_Notebook.ipynb` passed `validation_data=test_ds` to `model.fit()`. (3) Embedded `data_augmentation` inside the saved inference model. (4) Trained on leaked `train/`/`test/` splits. |
| **DenseNet121** | (1) **Missing preprocessing**: `best_densenet121_pcos.keras` fed raw `[0, 255]` pixels into DenseNet121 without `[0, 1]` rescaling and ImageNet channel-wise mean/std normalization. (2) Embedded `data_augmentation` inside the saved inference model. (3) Trained on leaked `train/`/`test/` splits. |
| **ConvNeXt-Tiny** | (1) Trained on leaked `train/`/`test/` splits (`44.06%` exact test-in-train overlap). (2) `models/best_convnexttiny_pcos.keras` had `convnext_tiny.trainable=False` (fine-tuning did not improve or was not saved). (3) No `class_weight` balancing. (4) Embedded `data_augmentation_pipeline` inside the saved model. (5) `compute_scorecam` evaluated only `32/768` channels (`4.2%`). |
| **EfficientNetV2B0** | (1) Trained on leaked `train/`/`test/` splits. (2) No unified comparison or XAI evaluation against the other three architectures. |

## 3. Standardized Corrections Applied Across All Four Models
1. **Leakage-Resistant Splits**: Identical `train_split.csv` (`8,038`), `val_split.csv` (`1,720`), and `test_split.csv` (`1,721`) with `SEED=42`.
2. **Exact Architecture-Specific Preprocessing**:
   - `Xception`: `Rescaling(1/127.5, offset=-1.0)` inside the model before the backbone.
   - `DenseNet121`: `Rescaling(1/255.0)` + `Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229^2, 0.224^2, 0.225^2])`.
   - `EfficientNetV2B0` & `ConvNeXtTiny`: `include_preprocessing=True` (expects `[0, 255]` float32).
3. **Training-Only Augmentation**: Removed augmentation layers from all model graphs; applied `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`, `RandomContrast(0.10)` exclusively to `train_ds`.
4. **Class Imbalance Handling**: Balanced `class_weight` computed strictly from `train_split.csv`.
5. **Two-Stage Transfer Learning**:
   - Stage 1: Frozen backbone, `Adam(lr=3e-4)`, `BinaryCrossentropy()`, `EarlyStopping(val_loss, patience=3, restore_best_weights=True)`, `ReduceLROnPlateau(val_loss, factor=0.5, patience=2)`.
   - Stage 2: Unfreeze top `30%` of backbone layers with all `BatchNormalization` layers kept frozen, `Adam(lr=1e-5)`, checkpointed strictly if `val_loss` improves over Stage 1.
6. **Strict Test Isolation**: `test_split.csv` is evaluated exactly once per model using fixed threshold `0.50` (`positive_class = infected (1)`).
