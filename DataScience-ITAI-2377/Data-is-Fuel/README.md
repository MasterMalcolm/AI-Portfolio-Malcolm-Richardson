# Lesson 2: Understanding Different Data Types for AI

**Course:** ITAI 2377  
**Author:** Malcolm Richardson  
**Notebook:** `L02_Malcolm_Richardson_ITAI_2377.ipynb`

---

## Problem Statement

Modern artificial intelligence systems rarely operate on a single uniform data format; instead, real-world pipelines must ingest and interpret heterogeneous modalities—most notably structured tabular records, raw pixel arrays in computer vision, and unstructured natural language text. Each modality imposes distinct storage structures, library workflows, preprocessing requirements, and learning challenges: tabular data depends on relational and behavioral pattern discovery, image data requires large-scale statistical feature extraction across high-dimensional pixel grids, and text data introduces linguistic ambiguity, context dependence, and formatting irregularities.

This lab investigates how AI workflows load, sample, inspect, and reason about all three core data modalities in Google Colab using a centralized dataset repository and standard Python/deep learning libraries.

---

## Approach and Methodology

The investigation is organized into four practical stages, pairing hands-on ingestion code with conceptual analysis of how AI systems process each data format:

### 1. Centralized Repository Setup & Environment Configuration
* Cloned the shared course repository (`https://github.com/patitimoner/itai2377-datasets.git`) directly into the Colab workspace (`/content/itai2377-datasets`) to ensure version consistency, avoid redundant manual downloads, and guarantee reproducibility across runs.
* Mounted Google Drive (`/content/drive`) to support persistent workspace integration alongside the cloned repository.

### 2. Structured Data Ingestion (Tabular Analysis)
* Loaded the e-commerce transaction dataset (`data/structured/Online Retail.csv`) into a `pandas` DataFrame via `pd.read_csv()` and inspected the schema and leading records using `df.head()`.
* Analyzed the predictive modeling requirements for customer purchase forecasting—identifying key signal categories including demographics, purchase history (frequency, recency, item types), product co-occurrence/accessory relationships, seasonal trends, external factors, and customer segmentation.

### 3. Image Data Ingestion & Balanced Sampling (Computer Vision)
* Loaded the 10-class **CIFAR-10** benchmark dataset across two major deep learning ecosystems to compare data-handling abstractions:
  * **TensorFlow/Keras:** Loaded NumPy arrays with `tensorflow.keras.datasets.cifar10.load_data()` and filtered a balanced subset of `10` images per class (`100` images total) using `np.where()`.
  * **PyTorch / TorchVision:** Loaded and converted images to tensors with `torchvision.datasets.CIFAR10(..., transform=transforms.ToTensor())` and extracted a matching `10`-per-class balanced subset (`100` images total) using `torch.utils.data.Subset`.
* Evaluated the conceptual gap between human few-shot visual recognition and deep learning's reliance on massive labeled image corpora.

### 4. Text Data Ingestion (Natural Language Processing)
* Read raw news records from `data/text/bbc-news-data.csv` using Python's native file I/O (`open(..., "r")`) wrapped in a `try/except FileNotFoundError` block for defensive error handling.
* Examined the structural and semantic challenges inherent to NLP, including lexical ambiguity, context sensitivity, metaphors, and sarcasm.

---

## Results and Evaluation

All five executable workflow cells ran cleanly in Google Colab, verifying end-to-end ingestion across structured, visual, and textual data sources:

| Stage / Modality | Dataset / Source | Library / Method | Verified Execution Outcome |
| :--- | :--- | :--- | :--- |
| **Repository Setup** | `patitimoner/itai2377-datasets` | `git clone` | Cloned `21` objects (`30.86 MiB`); verified `data/`, student notebook, and `README.md` |
| **Structured Data** | `Online Retail.csv` | `pandas.read_csv` | Loaded 8 columns (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`); verified UK invoice `536365` records (quantities `6–8`, unit prices `2.55–3.39`) |
| **Image Data (Keras)** | CIFAR-10 (`170.5 MB`) | `tf.keras.datasets` + `np.where` | Downloaded archive (`857s`) and assembled a balanced `100`-image subset (`10` images × `10` classes) |
| **Image Data (PyTorch)** | CIFAR-10 (`170 MB`) | `torchvision` + `Subset` | Downloaded archive (`13m 49s`), converted images to PyTorch tensors, and wrapped `100` balanced indices in a `Subset` object |
| **Text Data** | `bbc-news-data.csv` | Python `open()` + `try/except` | Successfully read and displayed BBC news records (`business` articles `001.txt`–`182.txt+`) with no file path errors |

### Diagnostic & Conceptual Observations
* **Data Structure & Cleaning Implications:** Reading `bbc-news-data.csv` as raw text revealed hybrid formatting—tab-separated fields (`category`, `filename`, `title`, `content`) embedded inside comma-delimited CSV rows with extensive trailing commas and escaped quotation marks. This demonstrates why raw text files require explicit delimiter parsing and cleaning before tokenization or NLP modeling.
* **Framework Interoperability:** Implementing identical `10`-per-class CIFAR-10 sampling in both Keras (eager NumPy array slicing) and PyTorch (lazy index wrapping via `Subset` and `ToTensor()` transforms) highlighted how different ML libraries balance memory efficiency and direct array manipulation, as well as the network overhead of downloading the same `170 MB` dataset twice independently.
* **Human vs. Machine Learning Efficiency:** Conceptual analysis underscored that while humans generalize from a handful of examples using abstraction, prior context, and common-sense reasoning, deep learning models depend on large, diverse datasets to learn statistical invariance across lighting, angles, and class variations.

---

## Learning Outcomes

Completing this notebook develops foundational engineering and conceptual skills for multi-modal AI pipelines:

1. **Reproducible Data Management:** Leveraging centralized Git dataset repositories and Colab workspace mounting to maintain consistent, maintainable, and reproducible ML experiments.
2. **Multi-Modal Data Ingestion:** Loading and inspecting tabular CSVs with `pandas`, pixel-grid image benchmarks with both TensorFlow/Keras and PyTorch/TorchVision, and raw text corpora with exception-safe Python file I/O.
3. **Class-Balanced Dataset Subsetting:** Constructing stratified subsets (`10` samples per class) using both NumPy boolean indexing (`np.where`) and PyTorch's `Subset` abstraction.
4. **Modality-Specific AI Pattern Reasoning:** Distinguishing how AI models extract value from each format—behavioral/relational patterns in tabular retail data, high-volume statistical feature extraction in computer vision, and contextual disambiguation and parsing in NLP.
