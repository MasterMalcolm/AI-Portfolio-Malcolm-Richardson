# AI Portfolio — Malcolm Richardson

**Name:** Malcolm Richardson  
**Program:** Applied AI & Robotics | Houston City College  
**Focus Areas:** Applied AI Systems, Data Science & Engineering, Computer Vision, Deep Learning, Hybrid RAG & Agentic Workflows  
**Repository:** [MasterMalcolm/AI-Portfolio-Malcolm-Richardson](https://github.com/MasterMalcolm/AI-Portfolio-Malcolm-Richardson)

This portfolio documents end-to-end coursework, engineering labs, and capstone systems completed across four core courses in the Applied AI & Robotics program at Houston City College—progressing from foundational exploratory data analysis and classical machine learning to PyTorch/TensorFlow computer vision, NLP embeddings, cloud and enterprise data pipelines, and safety-governed agentic AI systems.

---

## Skills & Technologies

| Domain | Skills & Technologies |
| :--- | :--- |
| **Languages & Core Data Stack** | Python, SQL (SQLite), HTML/CSS/JavaScript, Pandas, NumPy, SciPy, Matplotlib, Seaborn |
| **Machine Learning & Deep Learning** | Scikit-Learn (`GradientBoosting`, `RandomForest`, `SVC`, `DecisionTree`, `LogisticRegression`, `GridSearchCV`), PyTorch, TorchVision, TensorFlow, Keras (`tf.data`, CNNs) |
| **Computer Vision & Multi-Modal Data** | OpenCV, Scikit-Image (HOG, LBP, convolution kernels, histogram equalization), Pillow, Librosa (MFCC audio features), data augmentation, video frame processing |
| **NLP, Embeddings & Agentic RAG** | Hugging Face Transformers (`bert-base-uncased`), Sentence-Transformers (`all-MiniLM-L6-v2`), Gensim (`GloVe`), NLTK, ChromaDB, Rank-BM25, Reciprocal Rank Fusion (RRF), Groq / Gemini APIs, Programmatic RAG Triad evaluation |
| **Data Engineering, MLOps & Cloud** | Data contracts & quarantine pipelines, ELT warehousing, DAG orchestration (`TopologicalSorter` / Airflow patterns), 1D Kalman filtering, PII redaction, covariate drift monitoring, event-driven serverless workflows, FinOps cost modeling, least-privilege IAM |
| **Interfaces & Developer Tooling** | Gradio, Tkinter, interactive HTML/SVG web simulators, Google Colab, Jupyter Notebooks, Git & GitHub, Kaggle (`kagglehub`), NOAA NWS API |

---

## Courses

| Course | Focus & Description | Directory |
| :--- | :--- | :--- |
| **ITAI 2372 — Applied AI Systems** | Designs and builds end-to-end agentic AI applications combining predictive modeling, Hybrid RAG retrieval, deterministic safety guardrails, human-in-the-loop auditability, and interactive web/desktop operator consoles. | [AI-Applications-ITAI-2372](./AI-Applications-ITAI-2372/) |
| **ITAI 2377 — Data Science for AI and Robotics** | Covers the full AI data lifecycle: multi-modal ingestion (tabular, image, text, video, audio), deep learning preprocessing, GloVe vs. BERT embeddings, supervised classification, `tf.data` pipeline optimization, label-noise & drift auditing, enterprise ELT/DAG pipelines, cloud FinOps/IAM architecture, and an individual AI logistics capstone. | [DataScience-ITAI-2377](./DataScience-ITAI-2377/) |
| **ITAI 1378 — Computer Vision** | Builds visual perception systems from pixel-level math and 2D convolution filters through classical HOG/LBP feature extraction with SVM/Random Forest classifiers up to custom PyTorch Convolutional Neural Networks (CNNs). | [ComputerVision-ITAI-1378](./ComputerVision-ITAI-1378/) |
| **ITAI 1371 — Introduction to Machine Learning** | Introduces reproducible GitHub/Colab workflows, exploratory data storytelling, missing-value imputation, categorical encoding, and supervised classification benchmarking. | [MachineLearning-ITAI-1371](./MachineLearning-ITAI-1371/) |

---

## Featured Projects

### 1. Agentic Logistics AI — *Small Business Helper* (`ITAI 2372` & `ITAI 2377`)
An end-to-end freight logistics AI assistant minimizing Class 8 delivery delays across five multi-state corridors (`US-87`, `I-90`, `I-10`, `US-287`, `I-70`) by fusing three Kaggle datasets and live NOAA severe weather alerts with 1D Kalman sensor imputation, PII redaction, Gradient Boosted Decision Trees, ChromaDB + BM25 Hybrid RAG, and a 10-priority deterministic safety guardrail ladder audited in SQLite.
* **Key Results:** `91.1%` test accuracy (`0.975` ROC-AUC, `3.02 min` ETA MAE vs. `17.47 min` baseline), `10/10` operational edge-case pass rate with `100%` safety compliance (`1.000` MRR, `0.945` groundedness, `14.5 ms` p50 retrieval), and `$319.6k/mo` modeled cost-of-error savings over the static baseline (`$556.7k/mo` vs. unmanaged).
* **Links:** [Applied AI Systems README](./AI-Applications-ITAI-2372/README.md) · [Notebook (`AI-Logistics.ipynb`)](./AI-Applications-ITAI-2372/AI-Logistics.ipynb) · [Interactive Web Console (`InteractiveModule.html`)](./AI-Applications-ITAI-2372/InteractiveModule.html) · [Agentic Design Spec (PDF)](./AI-Applications-ITAI-2372/Agentic%20Design.pdf) · [AI Assistant Capstone README](./DataScience-ITAI-2377/AI-Assistant/README.md) · [Individual Project Report (PDF)](./DataScience-ITAI-2377/AI-Assistant/FN_MalcolmRichardson_IndividualProject_ITAI2377.pdf)

### 2. Chihuahua vs. Muffin CNN Classifier (`ITAI 1378`)
A custom three-block PyTorch Convolutional Neural Network (`ChihuahuaMuffinCNN`) with `Dropout(0.5)` and geometric training augmentations designed to separate visually deceptive RGB classes on a small `150`-image dataset.
* **Key Results:** Reached **`96.67%` validation accuracy** (`29/30` correct) and **`0.0565` validation loss** by Epoch 20 without memorization collapse.
* **Links:** [Project README](./ComputerVision-ITAI-1378/CNN/README.md) · [Notebook (`Lab05_CNN_Chihuahua_Muffin.ipynb`)](./ComputerVision-ITAI-1378/CNN/Lab05_CNN_Chihuahua_Muffin.ipynb) · [Lab Report (PDF)](./ComputerVision-ITAI-1378/CNN/LabReport.pdf)

### 3. Facial Recognition with Classical Computer Vision (`ITAI 1378`)
Benchmarks Histogram of Oriented Gradients (HOG) and Local Binary Patterns (LBP) across RBF-SVM and Random Forest classifiers on the 40-class Olivetti Faces dataset (`400` images) with strict stratified `60/20/20` splits and 5-fold cross-validation.
* **Key Results:** Selected **`SVM + HOG`** with **`96.3%` validation accuracy** and a **`0.037`** train–validation gap, outperforming `RF + HOG` (`88.7%`) and global `LBP` baselines (`41.2%` / `38.8%`).
* **Links:** [Project README](./ComputerVision-ITAI-1378/Classical-ML/README.md) · [Notebook (`Classical-Machine-Learning.ipynb`)](./ComputerVision-ITAI-1378/Classical-ML/Classical-Machine-Learning.ipynb) · [Lab Report (PDF)](./ComputerVision-ITAI-1378/Classical-ML/LabReport.pdf)

### 4. Optimizing Data Pipelines for CNNs & Drift Monitoring (`ITAI 2377`)
Benchmarks end-to-end neural data handling on `tf_flowers` (`3,670` images), `TextVectorization` + overlapping document chunking, Cohen's kappa & label-noise stress tests on `digits`, and post-deployment brightness drift alerting.
* **Key Results:** Cut warm-epoch `tf.data` iteration time by **`2×`** (`0.08s → 0.04s`), detected simulated lighting drift that dropped CNN test accuracy from `64.55%` to `33.45%`, and mapped label-noise degradation from `97.04%` (`0%` noise) down to `24.44%` (`85%` noise).
* **Links:** [Project README](./DataScience-ITAI-2377/Optimizing-Data-Pipelines/README.md) · [Notebook (`L09_Malcolm_Richardson_ITAI_2377.ipynb`)](./DataScience-ITAI-2377/Optimizing-Data-Pipelines/L09_Malcolm_Richardson_ITAI_2377.ipynb)

### 5. Enterprise ELT Pipeline & Event-Driven Cloud Workflow (`ITAI 2377`)
Two production-pattern data engineering projects for *FreshMart*: (a) an incremental watermark loader, SQLite ELT warehouse, fail-fast data contract, point-in-time feature pipeline, SHA-256 model registry, and `TopologicalSorter` DAG orchestrator with deploy gates; and (b) an event-driven object-storage/serverless quarantine workflow with GPU CapEx vs. OpEx/Spot cost modeling, budget alerting, and least-privilege IAM testing.
* **Key Results:** Reduced nightly ingestion by `96.7%` (`726 → 24` rows), enforced automated model promotion (`5.60` vs. `9.0` MAE), quarantined corrupt Day-5 exports automatically, and passed `6/6` cloud service-model and `6/6` IAM access assertions.
* **Links:** [Enterprise Pipeline README](./DataScience-ITAI-2377/Enterprise-Data/README.md) · [Lab 10 Notebook](./DataScience-ITAI-2377/Enterprise-Data/L10_Malcolm_Richardson_2377.ipynb) · [Cloud Workflow README](./DataScience-ITAI-2377/Data-in-the-Cloud/README.md) · [Lab 11 Notebook](./DataScience-ITAI-2377/Data-in-the-Cloud/L11_Malcolm_Richardson_ITAI_2377.ipynb)

### 6. Generative AI Embeddings: GloVe vs. BERT (`ITAI 2377`)
Implements regex cleaning, NLTK lemmatization, and pairwise cosine similarity analysis across `2,225` BBC News articles comparing `100`-D static GloVe averages against `768`-D contextual `bert-base-uncased` embeddings.
* **Key Results:** Demonstrated global-vs-local representation trade-offs—BERT achieved a `3×` wider category separation margin (`0.0587` vs. `0.0193`) and higher Cohen's $d$ (`1.12` vs. `0.95`), while GloVe led in Silhouette Score (`0.2480`) and Nearest Neighbor Precision@5 (`94.32%`).
* **Links:** [Project README](./DataScience-ITAI-2377/Generative-AI/README.md) · [Notebook (`L05_Notebook_MalcolmRichardson_ITAI2377.ipynb`)](./DataScience-ITAI-2377/Generative-AI/L05_Notebook_MalcolmRichardson_ITAI2377.ipynb)

### 7. Titanic Survival Prediction & Data Storytelling (`ITAI 1371`)
An end-to-end EDA, preprocessing, and binary classification study (`891` passengers) benchmarking `LogisticRegression` against `RandomForestClassifier` with precision/recall and rescue false-negative trade-off analysis.
* **Key Results:** Achieved **`78.21%` held-out test accuracy** with tightly matched `78.79%` training accuracy and documented survival drivers (`74.2%` female vs. `18.9%` male survival).
* **Links:** [Project README](./MachineLearning-ITAI-1371/Data-Storytelling/README.md) · [Notebook (`ML-Investigation.ipynb`)](./MachineLearning-ITAI-1371/Data-Storytelling/ML-Investigation.ipynb)

---

## Complete Repository Directory

| Course | Project / Lab | Documentation | Code / Primary Artifacts |
| :--- | :--- | :--- | :--- |
| **ITAI 2372** | Agentic Logistics AI & Interactive Showcase | [README](./AI-Applications-ITAI-2372/README.md) | [Notebook](./AI-Applications-ITAI-2372/AI-Logistics.ipynb) · [Interactive HTML](./AI-Applications-ITAI-2372/InteractiveModule.html) · [Design PDF](./AI-Applications-ITAI-2372/Agentic%20Design.pdf) · [Model Flowchart](./AI-Applications-ITAI-2372/Logistics%20AI%20Model%20Flowchart.pdf) · [Full Process Flowchart](./AI-Applications-ITAI-2372/Logistics%20Flowchart%20Full%20Process.pdf) · [AI Flowchart](./AI-Applications-ITAI-2372/Logistics%20Flowchart%20with%20AI.pdf) |
| **ITAI 2377** | Final Project: Small Business Helper AI Assistant | [README](./DataScience-ITAI-2377/AI-Assistant/README.md) | [Project Report (PDF)](./DataScience-ITAI-2377/AI-Assistant/FN_MalcolmRichardson_IndividualProject_ITAI2377.pdf) |
| **ITAI 2377** | Lab 11: Deploying a Data Workflow on a Cloud Platform | [README](./DataScience-ITAI-2377/Data-in-the-Cloud/README.md) | [Notebook](./DataScience-ITAI-2377/Data-in-the-Cloud/L11_Malcolm_Richardson_ITAI_2377.ipynb) |
| **ITAI 2377** | Lab 10: Designing an Enterprise Data Pipeline | [README](./DataScience-ITAI-2377/Enterprise-Data/README.md) | [Notebook](./DataScience-ITAI-2377/Enterprise-Data/L10_Malcolm_Richardson_2377.ipynb) |
| **ITAI 2377** | Lab 09: Optimizing Data Pipelines for CNNs | [README](./DataScience-ITAI-2377/Optimizing-Data-Pipelines/README.md) | [Notebook](./DataScience-ITAI-2377/Optimizing-Data-Pipelines/L09_Malcolm_Richardson_ITAI_2377.ipynb) |
| **ITAI 2377** | Lab 08: Video Game Sales Prediction (Decision Trees) | [README](./DataScience-ITAI-2377/Predict-Gaming-Sales/README.md) | [Notebook](./DataScience-ITAI-2377/Predict-Gaming-Sales/L08_Notebook_MalcolmRichardson_ITAI2377.ipynb) |
| **ITAI 2377** | Lab 05: Generative AI Text Preprocessing & Embeddings | [README](./DataScience-ITAI-2377/Generative-AI/README.md) | [Notebook](./DataScience-ITAI-2377/Generative-AI/L05_Notebook_MalcolmRichardson_ITAI2377.ipynb) |
| **ITAI 2377** | Lab 04: Deep Learning Multi-Modal Preprocessing | [README](./DataScience-ITAI-2377/Deep-Learning/README.md) | [Notebook](./DataScience-ITAI-2377/Deep-Learning/L04_Notebook_Richardson_ITAI2377.ipynb) |
| **ITAI 2377** | Lab 02: Data is Fuel (Tabular, Image & Text Ingestion) | [README](./DataScience-ITAI-2377/Data-is-Fuel/README.md) | [Notebook](./DataScience-ITAI-2377/Data-is-Fuel/L02_Malcolm_Richardson_ITAI_2377.ipynb) |
| **ITAI 1378** | Lab 05: Chihuahua vs. Muffin CNN (PyTorch) | [README](./ComputerVision-ITAI-1378/CNN/README.md) | [Notebook](./ComputerVision-ITAI-1378/CNN/Lab05_CNN_Chihuahua_Muffin.ipynb) · [Lab Report](./ComputerVision-ITAI-1378/CNN/LabReport.pdf) |
| **ITAI 1378** | Module 03: Computer Vision with Classical ML | [README](./ComputerVision-ITAI-1378/Classical-ML/README.md) | [Notebook](./ComputerVision-ITAI-1378/Classical-ML/Classical-Machine-Learning.ipynb) · [Lab Report](./ComputerVision-ITAI-1378/Classical-ML/LabReport.pdf) |
| **ITAI 1378** | Module 04: Image Processing (Pixels to Perception) | [README](./ComputerVision-ITAI-1378/Image-Processing/README.md) | [Notebook](./ComputerVision-ITAI-1378/Image-Processing/model.ipynb) · [Lab Report](./ComputerVision-ITAI-1378/Image-Processing/LabReport.pdf) |
| **ITAI 1371** | Midterm: Data Storytelling & Titanic Survival ML | [README](./MachineLearning-ITAI-1371/Data-Storytelling/README.md) | [Notebook](./MachineLearning-ITAI-1371/Data-Storytelling/ML-Investigation.ipynb) |
| **ITAI 1371** | Lab 01: Intro to GitHub, Colab & Kaggle | [README](./MachineLearning-ITAI-1371/Intro-to-GitHub/README.md) | [Notebook](./MachineLearning-ITAI-1371/Intro-to-GitHub/Getting-Started.ipynb) |

---

## Contact

* **Email:** [info@mastermalcolm.com](mailto:info@mastermalcolm.com)
* **LinkedIn:** [linkedin.com/in/malcolm-richardson-tech](https://www.linkedin.com/in/malcolm-richardson-tech/)
* **GitHub:** [github.com/MasterMalcolm](https://github.com/MasterMalcolm)
