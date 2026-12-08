# Video Game Sales Prediction — Machine Learning Lab

**Course:** ITAI 2377

**Author:** Malcolm Richardson

**Notebook:** `L08_Notebook_MalcolmRichardson_ITAI2377.ipynb`

## Problem Statement

Predicting whether an upcoming video game will become a commercial "hit" (defined as selling more than `1.0` million units globally) is a challenging real-world classification problem. Video game sales are heavily right-skewed—most titles sell well below the one-million-unit mark—which introduces significant class imbalance where raw classification accuracy can easily mask poor hit-detection performance. Additionally, historical sales datasets (`vgsales.csv`) include missing metadata (`Year` and `Publisher`), categorical fields that must be numerically encoded, and post-release columns (`Rank`, `Global_Sales`, and regional sales breakdowns) that would cause severe target leakage if mistakenly included as predictors.

This lab builds an end-to-end supervised machine learning pipeline using a Decision Tree classifier to predict commercial hits strictly from pre-release game attributes, evaluate performance across imbalance-aware metrics, reduce overfitting via hyperparameter tuning, and interpret which game characteristics drive predictions.

## Approach and Methodology

### 1. Environment Setup & Dataset Acquisition

* **Core Libraries:** Uses `numpy`, `pandas`, `matplotlib`, `seaborn` (`seaborn-v0_8-whitegrid` style with a `colorblind` palette), and `scikit-learn` (`train_test_split`, `GridSearchCV`, `cross_val_score`, `DecisionTreeClassifier`, `LabelEncoder`, and classification metrics/displays) with a fixed random seed (`42`) for reproducibility.

* **Resilient Data Loading:** Checks for an existing `vgsales.csv` file, falls back to public GitHub/Gist mirrors of Kaggle's Video Game Sales dataset (`gregorut/videogamesales`), or extracts a manually uploaded `videogamesales.zip` archive before loading the dataset into a DataFrame.

### 2. Exploratory Data Analysis & Target Definition

* **Schema & Distribution Inspection:** Profiles dataset structure and summary statistics (`df.info()`, `df.describe()`, `df.isnull().sum()`) and visualizes `Global_Sales` via a 50-bin histogram with a KDE curve and a vertical hit-threshold marker at `1M` units.

* **Binary Target Creation:** Defines the binary classification label `Hit = (df['Global_Sales'] > 1.0).astype(int)` (`0` = Not Hit, `1` = Hit > 1M units), tabulates exact class counts and percentages, and plots the class balance with annotated counts.

### 3. Data Cleaning, Encoding & Feature Engineering

* **Removing Non-Informative & Leaking Identifiers:** Drops `Rank` (which directly reflects `Global_Sales` ordering) and `Name` (unique title string) into `df_clean`.

* **Missing-Value Handling:** Audits missing values across columns, plots the release-year distribution with a median reference line, and imputes missing `Year` entries with the column median (cast to `int`) and missing `Publisher` entries with `'Unknown'` to preserve all observations.

* **Categorical Encoding:** Identifies object-type categorical columns (`Platform`, `Genre`, `Publisher`) and transforms each into integer labels using `LabelEncoder`, retaining fitted encoders in a dictionary for traceability.

* **Feature Engineering:** Derives `Regional_Sales_Sum` (`NA_Sales + EU_Sales + JP_Sales + Other_Sales`) for exploratory verification alongside five leakage-free pre-release features:

  * `Game_Age` (`max_year - Year`)

  * `Release_Decade` (`(Year // 10) * 10`)

  * Frequency encodings capturing ecosystem and catalog scale: `Platform_Game_Count`, `Publisher_Game_Count`, and `Genre_Game_Count`.

### 4. Leakage-Free Feature Selection & Splitting

* **Target Leakage Prevention:** Excludes `Hit`, `Global_Sales`, `NA_Sales`, `EU_Sales`, `JP_Sales`, `Other_Sales`, and `Regional_Sales_Sum` from the feature matrix `X`, ensuring the model learns exclusively from pre-release characteristics (`Platform`, `Year`, `Genre`, `Publisher`, `Game_Age`, `Release_Decade`, `Platform_Game_Count`, `Publisher_Game_Count`, and `Genre_Game_Count`).

* **Stratified Split:** Partitions the data into an `80/20` train-test split (`random_state=42`, `stratify=y`) so both sets preserve the original Hit/Not-Hit proportion.

### 5. Modeling, Hyperparameter Optimization & Interpretation

* **Baseline Classifier:** Trains a default `DecisionTreeClassifier(random_state=42)` on `(X_train, y_train)`, inspects its unconstrained tree depth and leaf count, and generates both class predictions (`y_pred`) and positive-class probabilities (`y_pred_proba`).

* **Cross-Validation & Grid Search:** Computes a 5-fold cross-validated `roc_auc` baseline via `cross_val_score`, then optimizes the tree with 5-fold `GridSearchCV` (`scoring='roc_auc'`, `n_jobs=-1`) across `384` parameter combinations:

| Hyperparameter | Search Grid |
| :--- | :--- |
| `criterion` | `['gini', 'entropy']` |
| `max_depth` | `[3, 5, 7, 10, 15, None]` |
| `min_samples_split` | `[2, 10, 25, 50]` |
| `min_samples_leaf` | `[1, 5, 10, 20]` |
| `class_weight` | `[None, 'balanced']` |

* **Interpretability:** Extracts and ranks `best_dt.feature_importances_` in both tabular and horizontal bar-chart formats to identify which pre-release features contribute most strongly to hit classification.

## Results and Evaluation

> **Execution Note:** The attached notebook contains all completed code cells in a clean, unexecuted state (`outputs: []`), so exact dataset-specific numerical values populate once the notebook is run end-to-end against `vgsales.csv`.

The evaluation suite assesses both the baseline and tuned models across six complementary metrics and four diagnostic visualizations designed specifically for imbalanced classification:

| Evaluation Component | Purpose in Pipeline |
| :--- | :--- |
| **Train vs. Test Accuracy** | Diagnoses overfitting by contrasting training memorization against held-out generalization |
| **Precision, Recall & F1-Score** | Measures hit-detection quality under class imbalance (`zero_division=0`) rather than relying on accuracy alone |
| **ROC-AUC & ROC Curves** | Evaluates probability ranking quality across all decision thresholds via side-by-side `RocCurveDisplay` overlays (`Initial` vs. `Tuned` vs. random baseline) |
| **5-Fold Cross-Validation ROC-AUC** | Validates hyperparameter stability across folds before touching the held-out test set |
| **Confusion Matrices** | Visualizes True Negatives, False Positives, False Negatives, and True Positives for both models using `ConfusionMatrixDisplay` |
| **Feature Importance Ranking** | Quantifies the relative split contribution of each pre-release attribute in the tuned tree |

### Key Analytical Takeaways Documented in the Notebook

* **Class Imbalance Awareness:** Because most games sell fewer than `1M` copies, pairing stratified splitting with Precision, Recall, F1-Score, and ROC-AUC prevents misleadingly optimistic assessments driven by majority-class accuracy.

* **Strict Leakage Control:** Dropping `Rank` and all sales columns from `X` prevents artificially inflated scores and forces the classifier to learn realistic pre-release commercial patterns.

* **Overfitting vs. Regularization:** An unconstrained default decision tree grows deep leaves that memorize training noise (high training accuracy, weaker test generalization); tuning `max_depth`, `min_samples_split`, `min_samples_leaf`, and `class_weight` via 5-fold `GridSearchCV` produces a shallower, better-regularized tree with stronger cross-validated ROC-AUC.

* **Primary Predictive Signals:** Feature importance inspection reveals how publisher scale (`Publisher_Game_Count`, `Publisher`), release era (`Year`, `Game_Age`), and platform ecosystem (`Platform`, `Platform_Game_Count`) influence hit probability.

## Learning Outcomes

Completing this lab builds practical mastery across four core supervised machine learning competencies:

1. **Real-World Data Exploration & Preprocessing:** Inspecting skewed target distributions, imputing missing numerical and categorical fields without discarding records, encoding categorical features with `LabelEncoder`, engineering frequency/temporal features, and systematically preventing target leakage.

2. **Decision Tree Classification & Imbalance-Aware Evaluation:** Training `DecisionTreeClassifier` models on stratified splits and evaluating them with confusion matrices, Precision, Recall, F1-Score, and ROC-AUC curves.

3. **Hyperparameter Tuning & Regularization:** Using 5-fold cross-validation and `GridSearchCV` to control tree complexity (`max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`) and balance bias against variance.

4. **Model Comparison & Feature Interpretation:** Comparing baseline and optimized models quantitatively and visually, and translating `feature_importances_` into domain-level insights about video game commercial performance.
