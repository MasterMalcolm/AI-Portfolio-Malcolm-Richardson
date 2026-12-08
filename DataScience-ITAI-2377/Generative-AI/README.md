# Data Preprocessing Lab: Generative AI

**Course:** ITAI 2377

**Author:** Malcolm Richardson

**Notebook:** `L05_Notebook_MalcolmRichardson_ITAI2377.ipynb`

**Dataset:** BBC News (`bbc-news-data.csv`, `2,225` articles across `5` categories)

**Environment:** Google Colab (T4 GPU) · Python · `pandas`, `numpy`, `nltk`, `scikit-learn`, `gensim`, `transformers`, `torch`, `seaborn`, `matplotlib`

---

## Problem Statement

Unstructured natural language data—such as news articles—contains inconsistent casing, punctuation, URLs, email addresses, irregular whitespace, stop words, and wide variance in document length that degrade downstream Generative AI and NLP representations. Even after cleaning, transforming raw text into dense numerical vectors requires choosing between fundamentally different representation paradigms: **static word embeddings** (such as GloVe), which assign a single fixed vector to each word regardless of context, and **contextual transformer embeddings** (such as BERT), which generate context-dependent representations through bidirectional self-attention.

This lab implements a complete text preprocessing and embedding pipeline on the BBC News corpus to evaluate how effectively GloVe and BERT preserve topical semantics across same-category versus different-category articles using cosine similarity, distribution visualizations, statistical effect sizes, and clustering/retrieval metrics.

---

## Approach and Methodology

### 1. Environment Setup & Exploratory Data Analysis
* Installed and configured core data science and deep learning libraries (`pandas`, `numpy`, `nltk`, `scikit-learn`, `gensim`, `transformers`, `torch`, `datasets`) along with NLTK linguistic resources (`punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`).
* Loaded `/content/bbc-news-data.csv`, standardized column names to `category`, `filename`, `title`, and `text`, verified zero missing values across all `2,225` records, computed per-category share percentages and mean character lengths, and visualized article length distributions with a category-grouped boxplot.

### 2. Text Cleaning & Linguistic Normalization
* **Regex Cleaning (`clean_text`):** Applied across all `2,225` articles (`df['cleaned_text']`) to lowercase text, replace URLs with `'the website'`, strip email addresses, remove punctuation/special characters (`[^\w\s]`), and normalize redundant horizontal whitespace, validated first on a custom sample string containing mixed punctuation, a URL, and an email address.
* **Tokenization, Stop-Word Removal & Lemmatization (`tokenize_and_process`):** Built an NLTK pipeline combining `word_tokenize()`, English `stopwords` filtering, and `WordNetLemmatizer()` to reduce words to dictionary base forms, demonstrated on article index `15` (a Business article on Chinese economic policy).

### 3. Document Embedding Generation
Two contrasting embedding strategies were implemented to encode every cleaned article:

* **Static Word Embeddings (`glove-wiki-gigaword-100` via Gensim):** Tokenized each cleaned article, retrieved `100`-dimensional pre-trained GloVe vectors for all in-vocabulary tokens, and computed the element-wise mean (`np.mean(embeddings, axis=0)`) with a zero-vector fallback for out-of-vocabulary cases.
* **Contextual Embeddings (`bert-base-uncased` via Hugging Face Transformers & PyTorch):** Tokenized input text with `truncation=True` and `padding=True`, executed inference without gradient tracking (`torch.no_grad()`), and extracted the `768`-dimensional `[CLS]` token hidden state (`outputs.last_hidden_state[:, 0, :]`) as the document vector.

### 4. Similarity, Statistical & Performance Evaluation
* Computed full `2,225 × 2,225` pairwise `cosine_similarity` matrices for both GloVe and BERT embeddings and isolated unique upper-triangle pairs (`k = 1`) into **Same-Category** and **Different-Category** groups.
* Visualized global similarity distributions (overlaid KDE density plots) and within- vs. across-category spreads (grouped boxplots).
* Quantified embedding quality using four complementary evaluation measures:
  1. **Category Separation Margin:** $\mu_{\text{same}} - \mu_{\text{diff}}$
  2. **Effect Size (Cohen's $d$):** Standardized mean difference between within-category and across-category similarities using pooled standard deviation
  3. **Silhouette Score:** Mean cluster cohesion vs. separation computed on cosine distance matrices ($D = \text{clip}(1 - S, 0, 2)$)
  4. **Nearest Neighbor Precision@5:** Fraction of each article's top-5 most similar neighbors (excluding self) belonging to the same news category.

---

## Results and Evaluation

### 1. Corpus Exploration Summary

The dataset is complete (`2,225` non-null articles across `5` balanced news categories) with an overall average length of `2,227.17` characters per article:

| Category | Dataset Share (%) | Average Length (Characters) |
| :--- | :---: | :---: |
| **Tech** | `18.0%` | `2,930.64` |
| **Politics** | `19.0%` | `2,657.15` |
| **Business** | `23.0%` | `1,944.18` |
| **Entertainment** | `17.0%` | `1,887.69` |
| **Sport** | `23.0%` | `1,863.12` |

Length distributions are right-skewed across all five categories, with long-form feature outliers extending beyond `15,000–25,000` characters in `politics`, `entertainment`, `tech`, and `sport`.

### 2. GloVe vs. BERT Embedding Evaluation

Evaluating all unique pairwise comparisons across the `2,225`-article corpus reveals a clear trade-off between **global category separation** and **local neighborhood structure**:

| Evaluation Metric | GloVe (`100`-D Mean) | BERT (`768`-D `[CLS]`) | Higher Performer |
| :--- | :---: | :---: | :---: |
| **Within-Category Mean Similarity** | `0.9725` (`±0.0175`) | `0.8139` (`±0.0530`) | — |
| **Across-Category Mean Similarity** | `0.9532` (`±0.0230`) | `0.7553` (`±0.0520`) | — |
| **Category Separation Margin** | `0.0193` | **`0.0587`** | **BERT** (`~3.0×` larger) |
| **Effect Size (Cohen's $d$)** | `0.9454` | **`1.1177`** | **BERT** |
| **Silhouette Score (Cosine Distance)** | **`0.2480`** | `0.1554` | **GloVe** |
| **Nearest Neighbor Precision@5** | **`0.9432`** | `0.9346` | **GloVe** (`+0.86 pp`) |

### 3. Diagnostic & Analytical Observations
* **Global Separation vs. Local Retrieval Trade-Off:** BERT spreads document representations much more broadly across cosine space (`0.65–0.90` density range) and achieves a substantially wider category separation margin (`0.0587` vs. `0.0193`) and stronger Cohen's $d$ (`1.1177` vs. `0.9454`). Conversely, GloVe achieves a stronger Silhouette Score (`0.2480` vs. `0.1554`) and edges out BERT on Top-5 Nearest Neighbor Precision (`94.32%` vs. `93.46%`).
* **Why GloVe Similarities Cluster Near `1.0`:** Because `get_word2vec_embedding()` averaged vectors directly over `df['cleaned_text']` without removing stop words, high-frequency function words pull all document vectors into a narrow cone (`0.95–0.99`), compressing absolute margins. Despite that compression, averaging across the *entire* article captures full-document topical keywords that keep local nearest neighbors (`k = 5`) highly accurate.
* **Why Out-of-the-Box BERT `[CLS]` Lags in Silhouette Score:** Using an un-fine-tuned `bert-base-uncased` `[CLS]` token without mean pooling over token hidden states—combined with BERT's `512`-token truncation limit on articles averaging `2,227` characters (and up to `2,931` characters in Tech)—discards late-article context and increases within-category variance (`±0.0530` vs. GloVe's `±0.0175`).
* **Regex Preprocessing Artifacts:** Stripping all punctuation without inserting spaces merged decimals and contractions (e.g., `14.27 → 1427`, `Japan's → japans`, `9.1% → 91`). Applying stop-word filtering prior to GloVe averaging, replacing punctuation with spaces (or preserving numeric decimals), and switching BERT pooling from raw `[CLS]` to attention-masked mean pooling or Sentence-BERT models are direct next steps for improving both representations.

---

## Learning Outcomes

Completing this lab builds core applied NLP and Generative AI competencies:

1. **End-to-End Text Preprocessing Engineering:** Implementing reproducible regex cleaning, NLTK tokenization, stop-word filtering, and WordNet lemmatization while auditing how cleaning rules alter downstream tokens and numeric values.
2. **Static vs. Contextual Embeddings:** Implementing both static document averaging (`glove-wiki-gigaword-100`) with out-of-vocabulary handling and contextual transformer inference (`bert-base-uncased` in PyTorch with `torch.no_grad()` and truncation).
3. **Multi-Metric Similarity & Clustering Evaluation:** Computing large-scale pairwise cosine similarity matrices and interpreting why multiple metrics—density/boxplot distributions, separation margin, Cohen's $d$, Silhouette Score, and Nearest Neighbor Precision@K—can tell different, complementary stories about embedding geometry.
4. **Scalability & Responsible AI Awareness:** Identifying practical engineering patterns for large text corpora (batching, `float32` memory management, vectorization, embedding caching) alongside critical evaluation of preprocessing and pre-trained embedding biases in news analysis.
