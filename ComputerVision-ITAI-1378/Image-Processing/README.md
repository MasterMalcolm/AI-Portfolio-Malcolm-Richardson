# Image Processing Lab: From Pixels to Perception

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MasterMalcolm/AI-Portfolio-Malcolm-Richardson/blob/main/ComputerVision-ITAI-1378/Image-Processing/model.ipynb)

**Course:** ITAI 1378 — Computer Vision (Module 04)  
**Author:** Malcolm Richardson  
**Platform:** Google Colab (Python 3.12)

---

## Problem Statement

Modern computer vision and generative AI systems rely on mathematical transformations of raw visual data, yet treating images solely through high-level black-box APIs obscures how visual information is structured, manipulated, and perceived by machines.

This project bridges the gap between theoretical computer vision concepts and practical pixel-level computation by building an end-to-end, traditional image processing workflow from scratch. Specifically, it addresses how to:

* Represent and inspect digital color and grayscale imagery as multi-dimensional numerical arrays (`uint8` matrices).
* Reduce dimensional and memory overhead through perceptually accurate color-space transformations without losing structural fidelity.
* Perform deterministic pixel-level (point), spatial-context (neighborhood/convolution), and image-wide (global histogram) enhancements using standard computer vision libraries.

---

## Approach and Methodology

The notebook follows a structured, modular pipeline progressing from image acquisition to pixel, neighborhood, and global transformations:

### 1. Environment & Image Acquisition
* **Libraries:** `opencv-python-headless` (`4.12.0`), `numpy` (`2.0.2`), `pillow` (`11.3.0`), and `matplotlib` (`3.10.0`).
* **Synthetic Test Asset:** Generates a deterministic `200 × 200 × 3` RGB test image (`test_image.jpg`) containing concentric geometric squares—red (`[255, 100, 100]`), green (`[100, 255, 100]`), and blue (`[100, 100, 255]`)—to make channel isolation, intensity shifts, and edge gradients directly verifiable. Also includes a URL acquisition helper (`download_sample_image`) for external images.
* **Color Space Alignment:** Converts OpenCV's default BGR ingest format to RGB (`cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`) prior to analysis and visualization.

### 2. Digital Image Fundamentals
* **Matrix Inspection:** Extracts array dimensions, data type (`uint8`), intensity bounds (`0–255`), byte footprint, and a `20 × 20` annotated numerical slice from the red channel (`img_rgb[90:110, 90:110, 0]`).
* **RGB Channel Decomposition:** Separates the 3D tensor into independent Red, Green, and Blue 2D matrices and plots their intensity histograms alongside a 3D matrix contour illustration.
* **Grayscale Conversion Comparison:** Evaluates three dimensionality-reduction strategies:
  1. **OpenCV Standard:** `cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)`
  2. **Simple Mean:** $\frac{R + G + B}{3}$
  3. **Weighted Luminance (Human Vision Optimized):** $0.299R + 0.587G + 0.114B$

### 3. Point Operations (Independent Pixel Transformations)
* **Brightness Adjustment (`adjust_brightness`):** Casts pixels to `int16` to prevent `uint8` wrap-around overflow/underflow, adds a constant offset (`+90`, `-90`), and clips back to `[0, 255]`.
* **Contrast Scaling (`adjust_contrast`):** Casts pixels to `float32`, multiplies by a scaling factor (`×1.75`, `×0.75`), and clips back to `[0, 255]`.

### 4. Neighborhood Operations (2D Spatial Convolution)
Applies custom $3 \times 3$ convolution kernels to the grayscale image via `cv2.filter2D`:

| Operation | Kernel Matrix | Purpose |
| :--- | :--- | :--- |
| **Gaussian-like Blur** | $\frac{1}{16}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix}$ | Weighted local averaging for noise smoothing |
| **Sobel Horizontal ($G_x$)** | $\begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$ | Detects vertical edge intensity transitions |
| **Sobel Vertical ($G_y$)** | $\begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$ | Detects horizontal edge intensity transitions |
| **Combined Edge Magnitude** | $\sqrt{G_x^2 + G_y^2}$ | Combines orthogonal gradients into unified edge maps |
| **Sharpening** | $\begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$ | Amplifies center-pixel contrast against direct neighbors |

### 5. Global Operations & Enhancement
* **Histogram Analysis & Equalization:** Evaluates image-wide pixel intensity distributions and applies histogram equalization to redistribute pixel intensities and enhance global contrast.

---

## Results and Evaluation

### Image Representation & Channel Statistics
Inspecting the synthetic RGB test image confirmed exact numerical mapping between visual shapes and underlying matrix values:

| Property / Channel | Observed Output |
| :--- | :--- |
| **RGB Tensor Shape** | `(200, 200, 3)` (`uint8`, range `0–255`) |
| **RGB Memory Footprint** | `120,000 bytes` |
| **Red Channel** | Min: `0` \| Max: `255` \| Mean: `53.9` |
| **Green Channel** | Min: `0` \| Max: `255` \| Mean: `33.3` |
| **Blue Channel** | Min: `0` \| Max: `255` \| Mean: `26.7` |

### Dimensionality & Memory Efficiency (Grayscale Conversion)
* Converting from RGB `(200, 200, 3)` to grayscale `(200, 200)` reduced memory usage from **`120,000` bytes to `40,000` bytes** (`33.3%` of original size—a **66.7% data reduction**).
* Visual comparison verified that OpenCV's grayscale conversion aligns closely with the perceptual weighted-luminance formula (`0.299R + 0.587G + 0.114B`), preserving structural contrast across the nested geometric boundaries better than an unweighted channel average.

### Point, Neighborhood & Global Processing Evaluation
* **Point Operations:** Histogram overlays confirmed that additive brightness shifts translate the entire intensity distribution left or right (`-90` / `+90`), whereas multiplicative contrast adjustments stretch (`×1.75`) or compress (`×0.75`) the spread of pixel intensities without introducing overflow artifacts.
* **Convolution Filtering:**
  * The normalized Gaussian-like kernel smoothly softened boundary transitions between the concentric squares.
  * The Sobel horizontal and vertical kernels selectively isolated perpendicular borders, and combining them via Euclidean magnitude ($\sqrt{G_x^2 + G_y^2}$) cleanly reconstructed all closed square perimeters.
  * The sharpening kernel accentuated high-frequency boundary transitions without altering uniform interior regions.
* **Histogram Equalization:** Redistributed clustered intensity bins across the `[0, 255]` dynamic range, improving visual separation across regions of the image.

---

## Learning Outcomes

Completing this laboratory demonstrated proficiency in the following foundational computer vision competencies:

1. **Numerical Image Representation:** Treating grayscale images as 2D matrices (`H × W`) and color images as 3D tensors (`H × W × 3`), including proper BGR-to-RGB color space handling and memory profiling.
2. **Safe Pixel-Level Arithmetic:** Preventing `uint8` integer overflow/underflow during point operations by upcasting (`int16` / `float32`) and clipping intensities to `[0, 255]`.
3. **Spatial Filtering & Convolution Mechanics:** Designing and interpreting $3 \times 3$ convolution kernels for smoothing, gradient-based edge detection (Sobel), and sharpening—the exact mathematical building blocks underlying convolutional neural networks (CNNs).
4. **Global Histogram Analysis:** Using pixel intensity histograms to diagnose exposure/contrast characteristics and applying global enhancement techniques such as histogram equalization.
5. **Traditional Vision Tooling:** Combining OpenCV, NumPy, Pillow, and Matplotlib in a reproducible workflow that provides transparent, pixel-accurate control over image transformations.

---
