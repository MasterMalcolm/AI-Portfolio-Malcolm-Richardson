# Computer Vision with Classical Machine Learning

[![Open In Colab](https://colab.research.google.com/github/MasterMalcolm/AI-Portfolio-Malcolm-Richardson/blob/main/L03_A_MalcolmRichardson_ITAI_1378.ipynb)](https://colab.research.google.com/github/MasterMalcolm/AI-Portfolio-Malcolm-Richardson/blob/main/L03_A_MalcolmRichardson_ITAI_1378.ipynb)

**Course:** ITAI 1378 — Computer Vision (Module 03)  
**Author:** Malcolm Richardson  
**Platform:** Google Colab / Python 3

---

## Problem Statement

Facial recognition on small datasets presents two core computer vision challenges: raw pixel arrays are high-dimensional and sensitive to pose, expression, and lighting variations, and limited samples per class make machine learning models highly prone to memorization rather than generalization.

This project implements an end-to-end classical machine learning pipeline for multi-class facial recognition using the Olivetti Faces dataset (400 grayscale images across 40 individuals, with only 10 images per person). Specifically, it investigates:

* How hand-crafted visual feature extractors—**Histogram of Oriented Gradients (HOG)** and **Local Binary Patterns (LBP)**—compress raw `64 × 64` pixel arrays while preserving discriminative facial structure or texture.
* How classical classifiers (**Support Vector Machines** and **Random Forests**) perform across different feature representations.
* Why relying on near-perfect training accuracy creates an overfitting trap, and how stratified data splitting and cross-validation produce realistic performance estimates for model selection.

---

## Approach and Methodology

### 1. Environment & Dataset Preparation
* **Tech Stack:** `numpy`, `scikit-learn`, `scikit-image`, `opencv-python-headless`, `matplotlib`, and `seaborn`.
* **Dataset:** `fetch_olivetti_faces(shuffle=True, random_state=42)` containing `400` grayscale face images (`64 × 64` pixels, flattened to `4,096` features) evenly distributed across `40` classes (`10` images per person).
* **Stratified Data Splitting:** To prevent data leakage and preserve class balance across all 40 subjects, the dataset is partitioned into three disjoint splits (`random_state=42`, `stratify=y`):
  * **Training Set:** `240` images (`60%`) — used for feature fitting and model training.
  * **Validation Set:** `80` images (`20%`) — used for model comparison, hyperparameter assessment, and overfitting diagnosis.
  * **Test Set:** `80` images (`20%`) — held out strictly for final, unbiased evaluation.

### 2. Feature Extraction Pipeline
Each image is transformed from raw pixels into structured descriptors prior to classification:

* **HOG (Shape & Edge Gradients):** Extracted via `skimage.feature.hog` (`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`), capturing local edge directions across facial landmarks (eyes, nose, mouth, and head contour).
* **LBP (Surface Texture):** Extracted via `skimage.feature.local_binary_pattern` (`radius=1`, `n_points=8`, `method='uniform'`), summarized into a normalized 10-bin intensity-invariant histogram (`density=True`).

### 3. Classical ML Classification & Comparison
Both feature sets are evaluated across two distinct classifier families:

* **Support Vector Machine (SVM):** Features are normalized with `StandardScaler` (fitted strictly on training data) and classified using an RBF-kernel SVM (`SVC(kernel='rbf', random_state=42)`).
* **Random Forest (RF):** Trained directly on unscaled features using `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`.

### 4. Overfitting & Cross-Validation Diagnostics
To examine the gap between memorization and generalization on HOG features, two Random Forest configurations are compared alongside 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):

* **High-Complexity RF:** `n_estimators=500`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`.
* **Depth-Constrained RF:** `n_estimators=100`, `max_depth=10`, `min_samples_split=5`, `min_samples_leaf=2`.

---

## Results and Evaluation

### Feature Dimensionality Comparison

| Feature Representation | Dimensions per Image | Reduction vs. Raw Pixels | Primary Information Captured |
| :--- | :---: | :---: | :--- |
| **Raw Pixels** | `4,096` | Baseline | Unstructured grayscale intensities |
| **HOG Features** | `1,764` | `-56.9%` | Spatial edge orientation & facial geometry |
| **LBP Features** | `10` | `-99.8%` | Global uniform local texture histogram |

### Model & Feature Benchmark (Validation Set)

| Model + Features | Training Accuracy | Validation Accuracy | Overfitting Gap (Train − Val) |
| :--- | :---: | :---: | :---: |
| **SVM + HOG** | `1.000` | **`0.963`** | **`0.037`** |
| **Random Forest + HOG** | `1.000` | `0.887` | `0.113` |
| **SVM + LBP** | `0.571` | `0.412` | `0.158` |
| **Random Forest + LBP** | `1.000` | `0.388` | `0.613` |

* **Feature Impact:** HOG substantially outperformed global LBP across both algorithms (`96.3%` vs. `41.2%` with SVM; `88.7%` vs. `38.8%` with Random Forest). Collapsing an entire face into a single 10-bin global LBP histogram discards spatial layout—making it impossible to distinguish where textures occur—whereas HOG retains spatially localized facial geometry.
* **Algorithm Impact:** With HOG features, the RBF-kernel SVM achieved `96.3%` validation accuracy with only a `3.7%` generalization gap, outperforming the 100-tree Random Forest (`88.7%` validation accuracy, `11.3%` gap).

### Overfitting & Cross-Validation Analysis (Random Forest on HOG)

| Configuration | 5-Fold CV Accuracy | Training Accuracy | Validation Accuracy | Overfitting Gap |
| :--- | :---: | :---: | :---: | :---: |
| **Unconstrained RF (`500` trees, `max_depth=None`)** | — | `1.000` | `0.925` | `0.075` |
| **Constrained RF (`100` trees, `max_depth=10`)** | `0.779 ± 0.075` | `1.000` | `0.750` | `0.250` |

* Individual 5-fold CV accuracies for the depth-constrained Random Forest ranged from **`0.646`** to **`0.875`** (`[0.646, 0.771, 0.875, 0.812, 0.792]`), underscoring how sensitive small-sample evaluation is to a single split.
* Although both Random Forest configurations achieved **`100.0%` training accuracy**, their validation scores diverged sharply (`92.5%` vs. `75.0%`). Restricting `max_depth=10` and `min_samples_leaf=2` across 40 classes with only 6 training samples per class limited the trees' ability to partition all 40 identities effectively, whereas the larger 500-tree ensemble reduced variance through bagging. In all cases, training accuracy alone hid the true generalization behavior.

### Final Model Selection
**Selected Model:** **`SVM + HOG`**

`SVM + HOG` was chosen as the top candidate based on achieving both the **highest validation accuracy (`96.3%`)** and the **smallest train–validation gap (`0.037`)**. Further improvements in a production setting would focus on expanding the dataset (more images per subject across varied head poses and facial expressions) and evaluating spatial grid LBP histograms or ensemble combinations.

---

## Learning Outcomes

1. **End-to-End Classical Vision Workflow:** Built a reproducible pipeline covering image loading, exploratory visualization, stratified splitting, feature extraction, feature scaling, training, and validation.
2. **Feature Engineering Trade-Offs:** Observed firsthand that compactness alone is not enough—while 10-bin global LBP achieved `99.8%` dimensionality reduction, retaining spatial structure via HOG (`1,764` features) was critical for accurate face classification.
3. **Algorithm–Feature Alignment:** Demonstrated why margin-based classifiers like RBF-SVM with `StandardScaler` excel on high-dimensional, low-sample-count visual descriptors compared to tree-based models.
4. **Diagnosing Overfitting vs. Generalization:** Learned why `100%` training accuracy is a misleading metric, how the train–validation accuracy gap exposes memorization, and how stratified k-fold cross-validation quantifies performance variance on small datasets.
5. **Data Discipline:** Applied strict train/validation/test separation to keep final evaluation unbiased and ready for real-world deployment decisions.

---
