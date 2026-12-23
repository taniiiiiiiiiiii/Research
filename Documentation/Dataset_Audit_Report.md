# PCOS Ultrasound Dataset Audit & Leakage-Resistant Splitting Report

## 1. Original Dataset Structure
- **Total Readable Images**: `11,784` (`0` corrupted or unreadable images).
- **Original Train (`train/`)**: `8,838` images (`5,088` infected, `3,750` non-infected).
- **Original Test (`test/`)**: `2,946` images (`1,696` infected, `1,250` non-infected).
- **Class Imbalance**: `6,784` infected (`57.57%`) vs. `5,000` non-infected (`42.43%`).
- **Patient Identifiers**: Unavailable in filenames or metadata (filenames follow patterns such as `image*.jpg`, `Image_resize_*.jpg`, `Image_SetA*.jpg`, `Image_SetB*.jpg`, `Image_SETA_*.jpg`, `Image_SETB_*.jpg`, `Image_Rotate_*.jpg`).

## 2. Critical Data Leakage & Integrity Findings
1. **Massive Exact Duplication**:
   - Out of `11,784` total images, only `3,996` have unique file SHA-256 and pixel SHA-256 hashes (`1,956` exact-duplicate groups; `66.09%` of the dataset consists of exact copies).
   - **`552` exact-pixel duplicate groups** span across the original `train/` and `test/` directories.
   - **`1,298` out of `2,946` original test images (`44.06%`)** have an **exact pixel-for-pixel match** in the original training set.
2. **Near-Duplicates & Resized Copies**:
   - Among the `3,996` unique-pixel images, pairwise 32x32 grayscale Pearson correlation (`r >= 0.985`, `MAE <= 10.0`) identified `1,241` near-duplicate pairs forming `3,269` strict near-duplicate clusters.
   - **`793` strict near-duplicate clusters** span across the original `train/` and `test/` splits.
3. **Cross-Class Label Conflicts**:
   - `35` strict near-duplicate clusters (`305` images, `2.59%` of the dataset) contain identical or near-identical images labeled as **both** `infected` and `non-infected` (typically `6–14` copies in `non-infected` and `1–2` copies in `infected`).
4. **Test-as-Validation Leakage in Original Notebooks**:
   - `PCOS_Xception.ipynb` and `PCOS_Xception_XAI_Research_Notebook.ipynb` passed `validation_data=test_dataset` to `model.fit()`, using the test set directly for early stopping, learning-rate scheduling, and checkpoint selection.

## 3. Corrected Leakage-Resistant Splitting Protocol
- **Label-Conflict Removal**: Excluded the `35` label-conflicting clusters (`305` images), leaving `11,479` clean images across `3,234` non-conflicting strict near-duplicate clusters.
- **Grouping & Stratification**: Used `StratifiedGroupKFold` (`n_splits=20`, `random_state=42`, `shuffle=True`) grouped by `strict_cluster` and stratified by `label`, assigning 14 folds to `train` (`70%`), 3 folds to `val` (`15%`), and 3 folds to `test` (`15%`).
- **Zero-Leakage Verification**: Verified `0` overlap across `train`, `val`, and `test` on `file_sha256`, `pixel_sha256`, and `strict_cluster`.

| Split | Total Images | % of Clean | Infected (1) | Non-Infected (0) | Infected % | Unique Pixel Hashes | Unique Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 8,038 | 70.02% | 4,723 | 3,315 | 58.76% | 2,778 | 2,265 |
| `val` | 1,720 | 14.98% | 1,012 | 708 | 58.84% | 556 | 486 |
| `test` | 1,721 | 14.99% | 1,011 | 710 | 58.74% | 589 | 483 |
| **Total** | **11,479** | **100.00%** | **6,746** | **4,733** | **58.77%** | **3,923** | **3,234** |

## 4. Documented Limitations
- Because patient-level identifiers are absent from the source dataset, grouping is performed at the exact/near-duplicate visual cluster level rather than the patient level. Multiple distinct views from the same patient (if any) cannot be guaranteed to reside in the same split.
- Offline-rotated variants (`Image_Rotate_*`, `Image_Rotate_Rotate_Right_*`) may exist in the source dataset if their 32x32 unrotated correlation fell below `0.985`.
