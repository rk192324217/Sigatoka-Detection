# Sigatoka Disease Detection in Banana Leaves
### Multi-Model Feature Fusion with Ensemble Classification

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-latest-189AB4?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

---

## Overview

This project detects **Sigatoka disease** in banana leaves using a deep feature fusion strategy. Rather than fine-tuning a single CNN end-to-end, three pre-trained DenseNet variants (DenseNet121, DenseNet169, DenseNet201) are used as frozen feature extractors. Their outputs are concatenated into a single high-dimensional feature vector, which is then fed to classical machine learning classifiers — Random Forest, Support Vector Machine, and XGBoost — for final classification.

Sigatoka (caused by *Mycosphaerella fijiensis* and *Pseudocercospora musae*) is one of the most economically damaging fungal diseases affecting banana crops worldwide. Early and accurate detection is critical to containing spread and reducing crop loss.

---

## Methodology

```
Banana Leaf Image (224×224)
        │
        ├──► DenseNet121 (frozen) ──► GlobalAveragePooling ──► 1024-dim vector
        │
        ├──► DenseNet169 (frozen) ──► GlobalAveragePooling ──► 1664-dim vector
        │
        └──► DenseNet201 (frozen) ──► GlobalAveragePooling ──► 1920-dim vector
                                                                        │
                                              Concatenate ──► 4608-dim fused vector
                                                                        │
                                              StandardScaler (zero mean, unit variance)
                                                                        │
                               ┌────────────────┬──────────────────────┤
                               ▼                ▼                      ▼
                     Random Forest (200)     SVM (linear)        XGBoost (200)
```

The key design choice here is **transfer learning without fine-tuning** — all DenseNet weights are locked, treating the models purely as feature transformers. This avoids the data requirements of full fine-tuning while still leveraging ImageNet-scale representations.

---

## Dataset

| Property | Details |
|---|---|
| Source | Custom dataset aggregated from multiple Kaggle sources |
| Classes | `diseased`, `healthy` |
| Balancing | Diseased class downsampled to 2,000 images |
| Healthy images | ~2,000 images |
| Total (post-balance) | ~4,000 images |
| Image size | Resized to 224 × 224 |
| Normalisation | Rescaled to [0, 1] |
| Train / Val split | 80% / 20% (stratified) |

The dataset was assembled by combining several publicly available banana leaf disease datasets from Kaggle into a single unified collection. Images were sourced from multiple contributors to maximise diversity in lighting conditions, camera angles, and disease presentation stages. The combined dataset was then packaged as `Sigotaka.zip` for use in this pipeline.

> **Note on balancing:** The original diseased class contained significantly more samples than the healthy class. Random downsampling was applied to bring both classes to 2,000 images, preventing the classifier from being biased toward the majority class. Oversampling alternatives (e.g. SMOTE) are noted in Limitations.

---

## Feature Extraction

Each image passes through three frozen DenseNet backbones. The final feature representation per image is formed by concatenating the three `GlobalAveragePooling2D` outputs:

| Model | Output Dimension |
|---|---|
| DenseNet121 | 1,024 |
| DenseNet169 | 1,664 |
| DenseNet201 | 1,920 |
| **Fused vector** | **4,608** |

All backbones were initialised with `weights="imagenet"` and `include_top=False`. No layers were unfrozen at any stage — this is pure feature extraction.

---

## Classifiers

Three classifiers were trained and evaluated on the fused feature vectors:

| Classifier | Key Hyperparameters |
|---|---|
| Random Forest | `n_estimators=200`, `random_state=42` |
| SVM | `kernel="linear"` |
| XGBoost | `n_estimators=200`, `learning_rate=0.05`, `max_depth=6`, `eval_metric="logloss"` |

---

## Results

| Classifier | Accuracy |
|---|---|
| Random Forest | 98.44% |
| SVM | **100.00%** |
| XGBoost | 98.91% |

All three classifiers were evaluated on a held-out test split (20% of the balanced dataset, ~800 images) that was never seen during feature extraction or training.

The SVM achieving perfect accuracy is the most notable result. A linear kernel finding a perfect separating hyperplane in the 4,608-dimensional fused feature space indicates that healthy and diseased leaves are **linearly separable** in that representation. This is a direct consequence of the multi-model fusion strategy: each DenseNet variant contributes a complementary perspective on the image, and together they produce features rich enough that no non-linear decision boundary is required. The RF (98.44%) and XGBoost (98.91%) scores further confirm that the fused features generalise well across different classifier families.

> **Caveat:** These results are on a controlled, balanced test set derived from the same Kaggle sources as the training data. Performance on unseen field images — captured under different lighting, angles, or disease progression stages — should be validated separately before drawing production-readiness conclusions.

---

## Project Structure

```
Sigatoka/
├── Sigatoka.ipynb          # Main notebook — end-to-end pipeline
└── README.md
```

The dataset (`Sigotaka.zip`) is loaded from Google Drive and is not committed to this repository.

---

## How to Run

**Requirements:** Google Colab (recommended) or a local environment with GPU support.

1. Clone this repository or open `Sigatoka.ipynb` directly in Google Colab.

2. Upload your dataset to Google Drive at the path:
   ```
   MyDrive/Sigotaka.zip
   ```

3. Run all cells in order. The notebook will:
   - Mount Google Drive and extract the dataset
   - Balance the class distribution
   - Extract features using three frozen DenseNet models
   - Train and evaluate RF, SVM, and XGBoost classifiers

4. Results are printed at the end of the notebook.

**Estimated runtime:** ~15–30 minutes on a Colab T4 GPU (feature extraction is the bottleneck).

---

## Dependencies

```
tensorflow >= 2.x
scikit-learn
xgboost
numpy
```

All dependencies are pre-installed in Google Colab. For local use:

```bash
pip install tensorflow scikit-learn xgboost numpy
```

---

## Key Design Decisions

**Why three DenseNets instead of one?**
Each DenseNet variant captures features at a different scale of representational capacity. DenseNet121 is lightweight and fast; DenseNet201 is deeper and captures more abstract features. Fusing all three gives the classifier a richer, more diverse feature space to work with — empirically, this tends to outperform single-model extraction on datasets of this size.

**Why classical ML on top of deep features?**
With ~4,000 images, training a full CNN classifier risks overfitting. Classical methods like SVM and Random Forest generalise well in high-dimensional spaces and are faster to train, easier to interpret, and less sensitive to dataset size than a fully connected classification head.

**Why freeze the DenseNet weights?**
Freezing prevents catastrophic forgetting of ImageNet features and keeps training computationally cheap. Since the goal is feature extraction rather than domain adaptation, frozen weights are appropriate here.

---

## Limitations

- The dataset size (~4,000 images) is relatively small for a production-grade model. Performance on unseen field conditions may vary.
- Downsampling the diseased class discards data — oversampling techniques (e.g. SMOTE on the feature vectors, or augmentation on the images) could be explored as an alternative.
- Only binary classification (healthy vs. diseased) is performed. Severity grading and distinguishing between Black Sigatoka and Yellow Sigatoka are left as future work.
- No augmentation pipeline was applied during feature extraction. Adding rotation, flipping, and colour jitter could improve generalisation.

---

## Future Work

- Add image augmentation (flip, rotate, brightness jitter) during feature extraction
- Explore severity grading as a multi-class problem (healthy / mild / moderate / severe)
- Fine-tune the top layers of DenseNet201 with a low learning rate for potential accuracy gains
- Export the best classifier with `joblib` and wrap it in a FastAPI inference endpoint
- Build a browser-based prediction interface for field use

---

## Author

**RK** · [github.com/rk192324217](https://github.com/rk192324217)

---

## License

This project is for academic and portfolio purposes.