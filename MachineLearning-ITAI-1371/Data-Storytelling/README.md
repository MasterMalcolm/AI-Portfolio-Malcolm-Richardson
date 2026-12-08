# Titanic Survival Prediction — End-to-End Machine Learning Investigation

**Course:** ITAI 1371 — Introduction to Machine Learning (Midterm Project)  
**Author:** Malcolm Richardson  
**Notebook:** `MT_MalcolmRichardson_ITAI1371.ipynb`

---

## Problem Statement

Predicting passenger survival from the 1912 RMS Titanic disaster is a classic binary classification and data storytelling problem. Raw passenger manifests contain mixed numerical and categorical attributes, missing demographic and cabin records, and strong underlying socioeconomic and behavioral patterns.

The objective of this project is to conduct an end-to-end machine learning investigation on the Titanic dataset (`891` passengers, `12` columns) to:

1. Uncover key survival drivers through Exploratory Data Analysis (EDA) and visual storytelling.
2. Clean missing values and encode categorical features for supervised learning.
3. Train, evaluate, and compare a baseline `LogisticRegression` classifier against a `RandomForestClassifier` to predict the binary target variable `Survived` (`0 = Did Not Survive`, `1 = Survived`).

---

## Approach and Methodology

### 1. Exploratory Data Analysis (EDA)

The dataset was loaded into Pandas (`891` rows × `12` columns) and analyzed using Matplotlib and Seaborn across two primary visual investigations:

* **Survival by Gender:** Grouped bar charts and countplots revealed a sharp disparity—`74.2%` of female passengers survived (`233` of `314`) compared to only `18.9%` of male passengers (`109` of `577`), aligning with the historical "women and children first" evacuation protocol.
* **Feature Correlations & Fare Distribution:** A correlation heatmap of numerical features (`Survived`, `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`) paired with a `Fare` vs. `Survived` boxplot quantified key socioeconomic trends:
  * `Pclass`: `-0.338` (strong negative correlation—higher class numbers / 3rd class had lower survival)
  * `Fare`: `+0.257` (moderate positive correlation—higher ticket fares associated with higher survival)
  * `Parch`: `+0.082` (weak positive)
  * `SibSp`: `-0.035` (weak negative)
  * `Age`: `-0.077` (weak negative)

### 2. Data Preparation & Feature Engineering

Initial missing-value inspection identified missing entries in `Age` (`177`), `Cabin` (`687`), and `Embarked` (`2`). Preprocessing steps included:

* **Missing Value Imputation:** Filled the `177` missing `Age` values with the median (`28.0` years) to preserve the central tendency without skewing the distribution.
* **Binary Encoding:** Mapped `Sex` to numerical values (`female = 0`, `male = 1`) in a new `Sex_encoded` column.
* **One-Hot Encoding:** Transformed `Embarked` (`C`, `Q`, `S`) using `pd.get_dummies(..., drop_first=True)`, creating `Embarked_Q` and `Embarked_S` while avoiding multicollinearity.

### 3. Train/Test Split & Modeling

* **Feature Matrix (`X`) & Target (`y`):** Selected `3` encoded features (`Sex_encoded`, `Embarked_Q`, `Embarked_S`) to predict `Survived`.
* **Data Split:** Performed an `80/20` split (`train_test_split`, `test_size=0.2`, `random_state=42`), producing `712` training samples and `179` test samples.
* **Models Trained:**
  1. **Baseline Model:** `LogisticRegression(max_iter=1000, random_state=42)`
  2. **Chosen Model:** `RandomForestClassifier(random_state=42)`

---

## Results and Evaluation

### Model Accuracy Comparison

| Model | Training Accuracy | Test Accuracy (`N = 179`) |
| :--- | :---: | :---: |
| **Logistic Regression (Baseline)** | — | **78.21%** |
| **Random Forest Classifier** | **78.79%** | **78.21%** |

The `RandomForestClassifier` achieved virtually identical training (`78.79%`) and test (`78.21%`) accuracy, indicating strong generalization with no overfitting on the selected feature set.

### Classification Report & Confusion Matrix (Random Forest)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 (Did Not Survive)** | `0.80` | `0.84` | `0.82` | `105` |
| **1 (Survived)** | `0.75` | `0.70` | `0.73` | `74` |
| **Macro Avg** | `0.78` | `0.77` | `0.77` | `179` |
| **Weighted Avg** | `0.78` | `0.78` | `0.78` | `179` |

* **Confusion Matrix (`[[88, 17], [22, 52]]`):**
  * **True Negatives (TN):** `88` passengers correctly predicted as not surviving
  * **False Positives (FP):** `17` passengers predicted to survive who did not
  * **False Negatives (FN):** `22` survivors missed by the model
  * **True Positives (TP):** `52` passengers correctly predicted as surviving

### Key Diagnostic Observations

* **Error Trade-Off:** For class `1` (Survived), precision (`0.75`) exceeded recall (`0.70`), meaning the model missed `30%` of actual survivors (`22` false negatives). In a real-time rescue context, false negatives are the more costly error because failing to identify a potential survivor could delay or prevent rescue efforts.
* **Feature Set Ceiling:** Both `LogisticRegression` and `RandomForestClassifier` converged to `78.21%` test accuracy because the input matrix only included `Sex_encoded`, `Embarked_Q`, and `Embarked_S`. Incorporating additional high-signal features identified during EDA—such as `Pclass`, `Fare`, and imputed `Age`—would give both models richer information to improve recall and overall accuracy.

---

## Learning Outcomes

1. **Exploratory Data Storytelling:** Using grouped aggregations, bar charts, correlation heatmaps, and boxplots in Matplotlib and Seaborn to uncover and communicate real-world survival patterns.
2. **Data Cleaning & Encoding:** Diagnosing missing values, justifying median imputation for skewed numerical data, and applying binary mapping and one-hot encoding (`drop_first=True`) to prevent multicollinearity.
3. **Supervised Classification Workflow:** Partitioning data into training and test sets, fitting a `LogisticRegression` baseline, and benchmarking an ensemble `RandomForestClassifier` in Scikit-Learn.
4. **Beyond-Accuracy Evaluation:** Interpreting precision, recall, F1-score, and confusion matrices to assess train/test generalization and weigh the real-world cost of false negatives versus false positives.
