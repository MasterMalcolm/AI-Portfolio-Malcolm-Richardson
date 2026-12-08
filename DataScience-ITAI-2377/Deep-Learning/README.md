# ITAI 2377 Lab 04: Deep Learning Data Preprocessing

**Course:** ITAI 2377  
**Author:** Malcolm Richardson  
**Date:** September 12, 2026  
**Notebook:** `L04_Notebook_Richardson_ITAI2377.ipynb`

---

## Problem Statement

Although deep learning architectures can automatically learn hierarchical feature representations from raw inputs, feeding unprocessed data directly into neural networks degrades convergence, wastes compute resources, and impairs generalization to unseen data. Real-world datasets across modalities suffer from inconsistent resolutions, library-specific color channel orderings, textual noise, missing timestamps, unscaled numerical ranges, and limited sample counts—challenges compounded by the memory and runtime constraints of Google Colab.

This lab demonstrates why preprocessing acts as a foundation for deep learning—delivering **standardization**, **noise reduction**, **training efficiency**, and **improved predictive accuracy**—by implementing end-to-end preprocessing pipelines across five distinct data modalities: images, text, time series, video, and audio.

---

## Approach and Methodology

All experiments were executed in Google Colab with Google Drive mounted (`/content/drive`), using modality-specific Python libraries to transform raw media and tabular records into clean, model-ready tensors.

### 1. Image Data Preprocessing (`OpenCV`, `scikit-image`, `NumPy`, `Matplotlib`)
* **Ingestion & Color Correction:** Loaded a high-resolution portrait (`/content/sample_photo.jpg`) using `cv2.imread()` and converted OpenCV's native BGR channel layout to standard RGB via `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` to correct blue-shifted skin tones.
* **Resizing & Grayscale Conversion:** Standardized spatial dimensions to `128 × 128` using `cv2.resize()` and generated a single-channel grayscale variant via `cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)`.
* **Normalization:** Scaled RGB pixel intensities to `[0, 1]` floating-point values using `skimage.img_as_float()`.
* **Data Augmentation:** Constructed a 2D affine rotation matrix around the image center (`angle = -30°`) using `cv2.getRotationMatrix2D()` and applied it with `cv2.warpAffine()` to simulate geometric variation for low-data training scenarios.

### 2. Text Data Preprocessing (`NLTK`, `string`)
* **Resource Setup:** Downloaded required NLTK corpora and tokenizers (`punkt_tab`, `punkt`, `stopwords`, and `wordnet`).
* **Tokenization & Case Folding:** Lowercased the sample sentence (`"Artificial intelligence combines dozens of research topics into a single discipline."`) and segmented it into word tokens via `word_tokenize()`.
* **Noise Filtering:** Removed English stop words (`stopwords.words('english')`) and punctuation characters (`string.punctuation`).
* **Lemmatization:** Reduced remaining tokens to their dictionary root forms using `WordNetLemmatizer()`.

### 3. Time Series Data Preprocessing (`pandas`, `NumPy`)
* **Dataset Construction:** Built a 5-day sequential DataFrame (`2024-01-01` through `2024-01-05`) containing a missing observation (`[10, 12, 15, np.nan, 18]`).
* **Missing-Value Imputation:** Applied backward fill (`df['Value'].fillna(method='bfill', inplace=True)`) to populate the `NaN` entry using the subsequent recorded value.
* **Min-Max Normalization:** Rescaled all numerical values proportionally into `[0, 1]` via `(Value - min_val) / (max_val - min_val)`.

### 4. Video Data Preprocessing (`OpenCV`, `Matplotlib`)
* **Frame Extraction:** Opened `/content/sample_video.mov` with `cv2.VideoCapture()`, verified stream availability (`cap.isOpened()`), and read a single sample frame (`cap.read()`).
* **Downsampling & Grayscale Conversion:** Resized the extracted frame to `80 × 60` pixels for lightweight computation and converted it directly from BGR to grayscale via `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`.

### 5. Audio Data Preprocessing (`Librosa`, `NumPy`, `Matplotlib`)
* **Audio Loading:** Loaded a 5-second clip from `/content/sample_audio.mp3` using `librosa.load(audio_path, duration=5)`.
* **Spectral Feature Extraction:** Extracted `20` Mel-Frequency Cepstral Coefficients (`n_mfcc=20`) via `librosa.feature.mfcc()` and plotted the time-frequency matrix with `librosa.display.specshow()`.
* **Z-Score Standardization:** Standardized the MFCC feature matrix using `(mfccs - np.mean(mfccs)) / np.std(mfccs)`.

### 6. Conceptual Analysis & Reflection
The notebook also documents five conceptual analyses—covering preprocessing necessity, normalization vs. standardization, data augmentation in medical imaging, leakage/missing-data pitfalls, and preprocessing for medical voice-recognition systems—followed by a reflective journal connecting each modality to downstream deep learning applications.

---

## Results and Evaluation

All five preprocessing pipelines executed successfully in Colab with verified visual and numerical outputs:

| Modality | Source Input | Key Transformations Applied | Verified Output / Result |
| :--- | :--- | :--- | :--- |
| **Image** | `/content/sample_photo.jpg` | BGR→RGB, resize `(128, 128)`, grayscale, `[0, 1]` float normalization, `-30°` rotation | Visually verified all 6 rendered stages: blue-tinted BGR original, natural RGB portrait, `128 × 128` square crop, grayscale, float-normalized, and `-30°` rotated output |
| **Text** | 12-token English sentence | Lowercase `word_tokenize`, stop-word & punctuation removal, `WordNetLemmatizer` | Reduced 12 tokens to 8 filtered tokens and 8 lemmatized roots (`combines → combine`, `dozens → dozen`, `topics → topic`) |
| **Time Series** | 5-day series with 1 `NaN` | Backward fill (`bfill`), Min-Max scaling | Imputed `2024-01-04` to `18.0`; normalized series `[0.000, 0.250, 0.625, 1.000, 1.000]` |
| **Video** | `/content/sample_video.mov` | Single-frame capture, resize `(80, 60)`, BGR→Grayscale | Successfully captured and rendered an `80 × 60` grayscale video frame without requiring separate RGB color correction |
| **Audio** | `/content/sample_audio.mp3` (5s) | 20 MFCC extraction, Z-score standardization | Generated MFCC spectrogram over `0–5s` with verified shape `(20, 216)` before and after standardization |

### Diagnostic Observations & Troubleshooting
* **OpenCV Channel Ordering:** Loading the portrait directly via `cv2.imread()` produced blue-tinted skin tones because OpenCV reads images in BGR order; explicitly converting to RGB resolved color distortion prior to downstream transforms.
* **NLTK Dependency Resolution:** Initial text tokenization required explicitly downloading the `punkt_tab` resource (`nltk.download('punkt_tab')`) to prevent a runtime lookup error, after which tokenization, filtering, and lemmatization completed cleanly.
* **Pandas Deprecation Warnings:** Executing `df['Value'].fillna(method='bfill', inplace=True)` raised two `FutureWarning` messages regarding chained assignment and the deprecated `method` parameter; replacing this with `df['Value'] = df['Value'].bfill()` ensures pandas 3.0 compatibility.
* **Audio Window Granularity:** Restricting audio ingestion to 5 seconds kept Colab execution fast while yielding a `(20, 216)` MFCC matrix, though shorter excerpts provide less temporal granularity than full-length recordings.

---

## Learning Outcomes

Completing this lab builds practical and conceptual readiness for multi-modal deep learning preprocessing pipelines:

1. **Multi-Modal Preprocessing Fluency:** Transforming images, text, time series, video frames, and audio clips into clean numerical representations using `OpenCV`, `scikit-image`, `NLTK`, `pandas`, and `Librosa`.
2. **Choosing Appropriate Scaling Strategies:** Understanding when to apply **Min-Max normalization** (`[0, 1]` bounded rescaling when extreme outliers are absent) versus **Z-score standardization** (unbounded rescaling that preserves data integrity when outliers are present).
3. **Preventing Preprocessing Pitfalls:** Mitigating **data leakage** by splitting out test data before training/fitting transformations, investigating missing-value causes before imputation (e.g., `bfill` or KNN imputation), and avoiding underfitting caused by overly aggressive outlier removal.
4. **Data Augmentation for Scarce Domains:** Applying geometric transformations such as rotation to expand training variety in data-constrained applications like medical image classification.
5. **Connecting Preprocessing to Real-World Deep Learning:** Mapping clean feature extraction to production applications—including CNN edge detection and neural style transfer (images/video), sentiment analysis (NLP), object velocity/direction tracking (video), and audio source separation or medical voice-to-note transcription (audio).

---

## References
* *Text Normalization with spaCy and NLTK* — Towards Data Science (`https://towardsdatascience.com/text-normalization-with-spacy-and-nltk-1302ff430119`)
