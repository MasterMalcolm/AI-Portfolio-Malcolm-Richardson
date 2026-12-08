# Lab 09: Optimizing Data Pipelines for CNNs

**Course:** ITAI 2377 — Data Science for AI and Robotics | Houston City College  
**Module:** Module 09: Advanced Neural Network Data Handling  
**Author:** Malcolm Richardson  
**Notebook:** `L09_Malcolm_Richardson_ITAI_2377.ipynb`  
**Stack:** TensorFlow `2.22.0` · TensorFlow Datasets (`tf_flowers`) · `scikit-learn` · `numpy` · `matplotlib`

---

## Problem Statement

Neural network performance in real-world AI and robotics systems is frequently bottlenecked not by model architecture, but by data engineering—how datasets are partitioned, fed into hardware, augmented, balanced, tokenized, annotated, and monitored after deployment. Raw image collections arrive at inconsistent resolutions with uneven class counts; unoptimized input loops leave CPUs and GPUs idle repeating disk reads and resizing on every epoch; unmasked padding or hard document splits distort text representations; unverified human annotations hide chance agreement and corrupt training labels; and real-world lighting or sensor shifts silently degrade deployed models without raising runtime errors.

This lab builds and benchmarks the full data-handling lifecycle across both vision and text workflows—covering stratified/three-way splitting, `tf.data` pipeline optimization, in-model CNN augmentation, class-imbalance mitigation, text vectorization/masking/chunking, inter-annotator agreement and label-noise tolerance, and post-deployment data drift detection.

---

## Approach and Methodology

All experiments use fixed random seeds (`42` for TensorFlow and NumPy) and run on a standard CPU environment.

### 1. Three-Way Dataset Partitioning & Class Balance Audit
* Loaded `tf_flowers` (`3,670` variable-resolution photos across `5` classes: `dandelion`, `daisy`, `tulips`, `sunflowers`, `roses`) using `tfds.load()` with an explicit `70% / 15% / 15%` split into training (`2,569`), validation (`551`), and held-out test (`550`) sets.
* Inspected raw image shapes and plotted class counts to measure baseline class imbalance before modeling.

### 2. `tf.data` Input Pipeline Optimization
* Standardized images to `96 × 96` RGB float tensors scaled to `[0, 1]` (`BATCH_SIZE = 32`, `AUTOTUNE = tf.data.AUTOTUNE`).
* Benchmarked a **naive pipeline** (`map -> batch`) against an **optimized pipeline** (`map(num_parallel_calls=AUTOTUNE) -> cache() -> shuffle(1000, seed=42)` [training only] `-> batch(32) -> prefetch(AUTOTUNE)`) across two full dataset passes.

### 3. In-Model Image Augmentation & CNN Comparison
* Built a Keras `Sequential` augmentation block (`RandomFlip("horizontal")`, `RandomRotation(0.1)`, `RandomZoom(0.1)`, and `RandomContrast(0.2)`) embedded directly inside the CNN so transformations run only during training and automatically switch off at validation/test time.
* Trained two identical 3-block CNNs (`Conv2D(16/32/64, 3×3, ReLU)` + `MaxPooling2D` -> `GlobalAveragePooling2D` -> `Dense(64, ReLU)` -> `Dense(5, softmax)`; `adam`, `sparse_categorical_crossentropy`) for `15` epochs—one baseline and one augmented—and compared learning curves and generalization gaps.

### 4. Imbalance Diagnostics & Balanced Class Weighting
* Generated a validation confusion matrix (`ConfusionMatrixDisplay`) for the augmented CNN to identify per-class error patterns.
* Computed inverse-frequency class weights via `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` to penalize errors on underrepresented classes more heavily.

### 5. Text Preprocessing: Vectorization, Padding, Masking & Overlapping Chunking
* Adapted `tf.keras.layers.TextVectorization(output_mode="int", output_sequence_length=10)` on sample sentences to examine integer tokenization, `0`-padding, and `[UNK]` (`1`) out-of-vocabulary mapping.
* Demonstrated automatic boolean padding masks via `tf.keras.layers.Embedding(..., mask_zero=True)`.
* Implemented `chunk_words(text, chunk_size=12, overlap=3)` using `step = chunk_size - overlap` (`9` words) to segment long documents without severing boundary context.

### 6. Inter-Annotator Agreement & Label Noise Stress Testing
* Evaluated `20` multi-class labels (`cat`, `dog`, `bird`) across two annotators using both raw agreement and chance-corrected **Cohen's kappa** (`cohen_kappa_score`).
* Corrupted training labels on `sklearn.datasets.load_digits` (`8 × 8` images, `10` classes, `70/30` stratified split, `LogisticRegression(max_iter=2000)`) across noise rates from `0%` to `85%` while evaluating on clean test labels.

### 7. Post-Deployment Data Drift Simulation & Alerting
* Simulated lighting/camera covariate shift by scaling held-out test image brightness by `0.35×` (`darken`) and re-evaluating the augmented CNN.
* Implemented an unsupervised input-monitoring function (`drift_alert`) that compares incoming batch mean pixel brightness against the training reference (`tolerance = 0.1`).

---

## Results and Evaluation

### 1. Dataset Balance & Computed Class Weights (`tf_flowers` Train Split, `N = 2,569`)

| Flower Class | Training Images | Share (%) | Balanced Class Weight |
| :--- | :---: | :---: | :---: |
| `dandelion` | `639` | `24.9%` | `0.80` |
| `tulips` | `531` | `20.7%` | `0.97` |
| `sunflowers` | `496` | `19.3%` | `1.04` |
| `roses` | `458` | `17.8%` | `1.12` |
| `daisy` | `445` | `17.3%` | `1.15` |

The dataset shows only mild imbalance (`1.44×` ratio between `dandelion` and `daisy`), with balanced weights properly up-weighting minority classes above `1.0` and down-weighting `dandelion` to `0.80`.

### 2. Input Pipeline Throughput & CNN Augmentation Comparison

| Experiment | Metric / Pass | Baseline / Naive | Optimized / Augmented | Key Observation |
| :--- | :--- | :---: | :---: | :--- |
| **`tf.data` Pipeline** | Pass 1 (cold) | `0.10s` | `0.19s` | Cache population adds slight Pass 1 overhead |
| **`tf.data` Pipeline** | Pass 2 (warm) | `0.08s` | **`0.04s`** | `2×` faster than naive (`4.75×` faster than own Pass 1) via `cache()` + `prefetch()` |
| **15-Epoch CNN** | Train Accuracy | `64.27%` (`loss: 0.8762`) | `66.52%` (`loss: 0.8853`) | Augmented model trains ~1s/epoch slower (`~3s` vs. `~2s`) |
| **15-Epoch CNN** | Validation Accuracy | `65.88%` (`loss: 0.8787`) | `64.25%` (`loss: 0.9266`) | Train–Val gap stayed tight (`-0.02` vs. `+0.02`); short 15-epoch runs often precede augmentation's long-run payoff |

In the validation confusion matrix, the augmented CNN most frequently confused `roses` and `tulips` (shared red/pink/orange hues and upright clustered petals at `96 × 96` resolution), with secondary overlap between yellow `dandelion` and `sunflowers`.

### 3. Text Pipeline Verification
* **Vectorization & OOV Handling:** Four variable-length sentences mapped cleanly to `10`-token integer arrays padded with `0`s; an unseen test word (`"robot"` in `"the robot works"`) mapped to `[7, 1, 4, 0, ...]` (`1 = [UNK]`).
* **Masking:** `Embedding(..., mask_zero=True)` produced exact binary masks (`1` for real tokens, `0` for padding) preventing filler zeros from biasing downstream layers.
* **Overlapping Chunks:** A `50`-word passage segmented into `6` chunks of up to `12` words with `3`-word overlaps (`step = 9`), preserving phrases across chunk boundaries.

### 4. Labeler Agreement, Label Noise & Data Drift

| Diagnostic Test | Condition / Input | Measured Result | Engineering Takeaway |
| :--- | :--- | :---: | :--- |
| **Annotator Agreement** | `20` items (`4` disagreements: indices `2, 7, 12, 15`) | Raw: `80%` · **Cohen's $\kappa$: `0.68`** | Raw agreement overstates consistency by ignoring chance agreement |
| **Label Noise (`digits`)** | `0%` / `10%` / `30%` / `50%` / `85%` wrong train labels | **`97.04%` -> `94.81%` -> `91.11%` -> `85.74%` -> `24.44%`** | Linear models tolerate moderate *random* noise before collapsing past `70%` toward the `10%` random baseline, but real systematic noise remains dangerous |
| **Covariate Drift (`tf_flowers`)** | Normal test vs. `0.35×` darkened test photos | **`64.55%` -> `33.45%`** (`-31.10 pp`) | Severe silent accuracy degradation with zero software errors |
| **Brightness Drift Alert** | Reference mean `0.393` (`tolerance = 0.1`) | Normal `0.401` (`False`) · Dark `0.140` (`True`) | Simple input statistics flag covariate shift immediately without needing ground-truth labels |

---

## Learning Outcomes

Completing this lab establishes practical data-centric AI engineering skills across vision, NLP, and production monitoring:

1. **Leakage-Free Splitting & Pipeline Engineering:** Partitioning datasets into distinct train/validation/test roles (including batch/time-grouped splits for industrial systems) and ordering `tf.data` operations (`map -> cache -> shuffle -> batch -> prefetch`) to eliminate I/O bottlenecks across multi-epoch training.
2. **Label-Preserving Augmentation & Class-Imbalance Handling:** Selecting domain-appropriate visual augmentations (and avoiding label-inverting transforms like flipping digits or directional signs), diagnosing per-class confusion matrices, and pairing class weighting with resampling strategies.
3. **Variable-Length Text Representation:** Managing tokenization, out-of-vocabulary tokens (`[UNK]`), zero-padding masks, and overlapping document chunking for sequence and retrieval models.
4. **Annotation Quality Assurance:** Auditing labelers with chance-corrected metrics (Cohen's kappa, minority-class F1, inter-annotator confusion matrices, and golden-set checks) rather than misleading raw agreement scores on imbalanced tasks.
5. **Production Drift Monitoring & Root-Cause Triage:** Detecting silent post-deployment covariate shift via unsupervised input-feature statistics and executing a structured investigation separating serving-pipeline bugs, input drift, label noise, and concept drift.
