# Chihuahua vs. Muffin Classifier using Convolutional Neural Networks

## Problem Statement

Distinguishing visually similar objects—such as Chihuahuas and blueberry muffins—is a classic image classification challenge because both classes share overlapping color palettes, round contours, and dark circular regions (eyes/noses vs. blueberries/chocolate chips). Traditional fully connected neural networks flatten raw pixels immediately, discarding 2D spatial relationships and struggling to capture local visual patterns.

This project replaces a traditional neural network baseline with a PyTorch Convolutional Neural Network (CNN) designed to learn spatial hierarchies of visual features directly from RGB images. Because the dataset contains only 150 total images (120 training and 30 validation), the workflow must also prevent overfitting and generalize reliably to unseen images.

---

## Approach and Methodology

### 1. Environment & Data Pipeline

The notebook clones the `workshop-chihuahua-vs-muffin` repository and runs in Python 3.12 with PyTorch (`2.8.0+cu126`) and Torchvision (`0.23.0+cu126`) on CPU, alongside NumPy, Pillow, Matplotlib, `tqdm`, and `torchsummary`.

The image dataset is structured into separate training and validation directories loaded with `torchvision.datasets.ImageFolder`:

* **Training Set:** `120` images (`65` Chihuahuas, `55` Muffins)
* **Validation Set:** `30` images (`17` Chihuahuas, `13` Muffins)
* **Classes:** `2` (`chihuahua`, `muffin`)
* **Input Resolution:** Resized to `224 × 224` RGB (`3` channels)
* **Training Augmentations & Normalization:** `Resize((224, 224))`, `RandomHorizontalFlip()`, `RandomRotation(10)`, `ToTensor()`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
* **Validation Preprocessing:** `Resize((224, 224))`, `ToTensor()`, and identical ImageNet normalization (no random augmentation)
* **DataLoaders:** `batch_size=32`, `num_workers=4`, with shuffling enabled for training (`4` batches/epoch) and disabled for validation (`1` batch/epoch)

### 2. CNN Architecture (`ChihuahuaMuffinCNN`)

The custom PyTorch model combines a three-stage convolutional feature extractor (`Conv2d` with `3 × 3` kernels, `stride=1`, `padding=1`, `ReLU`, and `2 × 2` `MaxPool2d`) with a two-layer fully connected classification head regularized by Dropout:

| Layer / Stage | Configuration | Output Shape | Trainable Parameters |
| :--- | :--- | :--- | :---: |
| **Conv Block 1** | `Conv2d(3 → 32, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `[-1, 32, 112, 112]` | `896` |
| **Conv Block 2** | `Conv2d(32 → 64, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `[-1, 64, 56, 56]` | `18,496` |
| **Conv Block 3** | `Conv2d(64 → 128, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `[-1, 128, 28, 28]` | `73,856` |
| **Flatten + FC 1** | `flatten` → `Linear(100,352 → 512)` + `ReLU` + `Dropout(0.5)` | `[-1, 512]` | `51,380,736` |
| **Output Layer** | `Linear(512 → 2)` | `[-1, 2]` | `1,026` |

In total, the network contains `51,475,010` trainable parameters (`196.36 MB` parameter footprint; `245.18 MB` estimated total memory including the `48.25 MB` forward/backward pass and `0.57 MB` input tensor).

### 3. Training & Optimization Setup

The model is trained for `20` epochs using a unified train/validation loop:

* **Loss Function:** `nn.CrossEntropyLoss()`
* **Optimizer:** `optim.Adam(model.parameters(), lr=0.01)` (`betas=(0.9, 0.999)`, `eps=1e-08`, `weight_decay=0`)
* **Phase Management:** Switches explicitly between `model.train()` (activating dropout and gradient tracking via `torch.set_grad_enabled(True)`) and `model.eval()` (disabling dropout and gradient computation for validation)

---

## Results and Evaluation

### Training Progression

Training and validation metrics tracked across the 20 epochs show rapid convergence from Epoch 4 onward, reaching `96.67%` validation accuracy by Epoch 11 and achieving the lowest validation loss on the final epoch:

| Epoch | Train Loss | Train Accuracy | Validation Loss | Validation Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `0.6737` | `75.83%` | `0.7205` | `63.33%` |
| **3** | `0.5764` | `57.50%` | `0.6265` | `53.33%` |
| **4** | `0.4744` | `79.17%` | `0.5389` | `80.00%` |
| **7** | `0.1131` | `95.83%` | `0.2343` | `86.67%` |
| **10** | `0.1344` | `96.67%` | `0.2966` | `90.00%` |
| **11** | `0.1754` | `96.67%` | `0.0814` | `96.67%` |
| **15** | `0.0194` | `100.00%` | `0.0662` | `96.67%` |
| **16** | `0.0631` | `97.50%` | `0.2042` | `90.00%` |
| **20** | `0.0975` | `96.67%` | **`0.0565`** | **`96.67%`** |

### Final Evaluation & Diagnostic Observations

* **Final Validation Accuracy:** `96.67%` (`0.9667`), correctly classifying 29 of the 30 validation images, with predictions visually inspected across a 30-image evaluation grid.
* **Strong Generalization on Small Data:** Despite the small training set (`120` images) and high parameter count (`51.48M` parameters, `99.8%` of which reside in the first dense layer mapping `100,352 → 512`), combining `Dropout(0.5)` with random horizontal flips and rotations enabled the CNN to maintain `96.67%` validation accuracy with a low final validation loss (`0.0565`).
* **Optimization Volatility:** Brief dips at Epoch 3 (`53.33%` validation accuracy) and Epoch 16 (`90.00%` validation accuracy, `0.2042` validation loss) reflect the relatively aggressive `0.01` Adam learning rate and small mini-batch count (`4` training batches per epoch). Replacing the `100,352`-feature flatten layer with global average pooling (`AdaptiveAvgPool2d`) or lowering the learning rate with a scheduler would substantially cut parameter count and smooth late-epoch loss fluctuations.

---

## Learning Outcomes

Completing this project builds practical proficiency across core deep learning and computer vision workflows:

1. **CNN Spatial Feature Learning:** Designing stacked `Conv2d → ReLU → MaxPool2d` blocks to extract progressively higher-level visual representations from raw `224 × 224` RGB tensors.
2. **PyTorch Data Engineering:** Organizing folder-labeled datasets with `datasets.ImageFolder`, applying training-only augmentations alongside ImageNet normalization via `transforms.Compose`, and batching inputs with `DataLoader`.
3. **Architecture Profiling & Regularization:** Inspecting layer output shapes, parameter distribution, and memory usage with `torchsummary`, and mitigating overfitting on small datasets using `Dropout` and geometric augmentation.
4. **End-to-End PyTorch Training Loops:** Implementing `CrossEntropyLoss`, `Adam` optimization, backpropagation (`zero_grad`, `backward`, `step`), and proper `train()`/`eval()` mode switching with `torch.set_grad_enabled`.
5. **Model Evaluation & Visual Verification:** Monitoring per-epoch loss and accuracy curves to track convergence and visually inspecting predictions on held-out validation images.

---

## How to Run

1. Clone the workshop repository and navigate into the project directory:
   ```bash
   git clone https://github.com/patitimoner/workshop-chihuahua-vs-muffin.git
   cd workshop-chihuahua-vs-muffin
   ```
2. Install or upgrade the required dependencies (PyTorch, Torchvision, Matplotlib, `tqdm`, and `torchsummary`):
   ```bash
   pip install torch torchvision matplotlib tqdm torchsummary
   ```
3. Open `CNN_1 Chihuahua or Muffin.ipynb` in Jupyter Notebook or Google Colab and execute all cells sequentially.
