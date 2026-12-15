# Accuracy Is Not Enough: Efficiency, Corruption Robustness & Spatial Attribution in Traffic Sign Recognition (GTSRB)

[![Framework](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow)](https://www.tensorflow.org/)
[![Hardware](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?logo=nvidia)](https://www.nvidia.com/)
[![Dataset](https://img.shields.io/badge/Dataset-GTSRB%20(43%20Classes)-blue)](https://benchmark.ini.rub.de/)
[![Course](https://img.shields.io/badge/Course-AI604%20Deep%20Learning-informational)]()

A controlled, leak-free deep learning benchmark evaluating **clean accuracy, rare-class recall, real-time GPU latency, out-of-distribution weather/sensor robustness, confidence calibration, and Grad-CAM spatial attribution** on the 43-class **German Traffic Sign Recognition Benchmark (GTSRB)** at $64 \times 64 \times 3$ resolution.

**Authors:** Muhammad Hamza & Rafi Ahmed

---

## 📌 Project Motivation & Research Questions

While modern CNNs routinely achieve ~98% accuracy on clean daytime traffic sign images, real-world Advanced Driver-Assistance Systems (ADAS) and autonomous vehicles require multi-axis reliability:

1. **RQ1 — Clean Performance vs. Deployment Efficiency:** How do a lightweight custom CNN trained from scratch (`Baseline CNN`), `ResNet50V2`, and `EfficientNet-B0` compare in Top-1 accuracy, Macro-F1, Rare-5 class recall, and GPU-synchronized per-image latency (`batch_size=1` and `batch_size=32`)?
2. **RQ2 — Out-of-Distribution Corruption Robustness & Calibration:** How severely do five parameterized weather and sensor corruptions (*Gaussian Noise, Motion Blur, Low Contrast, Darkness, and Spatial Occlusion* across Severity Levels 1–4) degrade accuracy, and do failing models exhibit overconfident wrong predictions?
3. **RQ3 — Visual Attribution & Backbone Downsampling Fidelity:** Do Grad-CAM saliency overlays confirm reliance on inner sign symbols rather than background clutter, and how does downsampling depth ($16\times$ vs. $32\times$) affect spatial localization on $64 \times 64$ crops?

---

## 🛡️ Methodological Safeguards

* **Zero Data Leakage (Physical Track Grouping):** GTSRB records 30 sequential video frames per physical road sign. All 39,209 training frames are grouped by physical track ID prior to an 80/20 `GroupShuffleSplit`, guaranteeing **0 overlapping physical signs** between training (`31,349` images / `1,045` tracks) and validation (`7,860` images / `262` tracks), evaluated on the `12,630` official held-out test images.
* **Domain-Safe (Flip-Free) Augmentation:** Applies random rotation ($\pm 15^\circ$), translation ($\pm 8\%$), zoom ($\pm 10\%$), and brightness/contrast jitter ($\pm 20\%$) while strictly **excluding horizontal/vertical flips** so directional signs (*Turn left ahead* vs. *Turn right ahead*) preserve their true labels.
* **Fair Controlled Training:** All models train on $64 \times 64 \times 3$ inputs with an identical classification head (`GlobalAveragePooling2D` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(43)`), `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `SparseCategoricalCrossentropy(from_logits=True)`, `ModelCheckpoint`, `ReduceLROnPlateau` (`factor=0.5, patience=2`), and `EarlyStopping` (`patience=5`).

---

## 🏗️ Custom `Baseline CNN` Architecture (401,387 Parameters)

Designed for low-latency embedded inference while preserving a **$4 \times 4$** final feature map ($16\times$ downsampling) for sharp spatial attribution:

| Stage | Layer Configuration | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| **Input** | RGB Crop + `Rescaling(1./255)` | `(64, 64, 3)` | 0 |
| **Block 1** | `Conv2D(32, 3×3, same)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(32, 32, 32)` | 1,024 |
| **Block 2** | `Conv2D(64, 3×3, same)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(16, 16, 64)` | 18,752 |
| **Block 3** | `Conv2D(128, 3×3, same)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(8, 8, 128)` | 74,368 |
| **Block 4** | `Conv2D(256, 3×3, same)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(4, 4, 256)` | 296,192 |
| **Head** | `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(43)` | `(43,)` | 11,051 |
| **Total** | **Trainable:** `400,427` \| **Non-trainable BN:** `960` | **43 Logits** | **401,387** |

---

## 📊 Key Experimental Results

### Table I: Clean Test Performance & GPU Latency (`12,630` Test Images, NVIDIA Tesla T4)

| Architecture | Params | Top-1 Acc | Macro-F1 | Rare-5 Recall | Latency (`BS=1`) | Latency (`BS=32`) | Final Grid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** *(From Scratch)* | **0.40M** | 98.00% | 96.69% | 88.11% | **1.871 ms** (~535 FPS) | **0.090 ms** | **4×4** (`block4_relu`) |
| **ResNet50V2** *(Pretrained)* | 23.65M | 98.17% | 97.05% | **95.78%** | 8.570 ms | 0.464 ms | 2×2 (`post_relu`) |
| **EfficientNet-B0** *(Pretrained)* | 4.10M | **98.39%** | **97.49%** | 92.89% | 8.895 ms | 0.364 ms | 2×2 (`top_activation`) |

### Table II: Severe Out-of-Distribution Shift (Level 4) & Error Calibration

| Architecture | Mean Level-4 Acc | Drop vs. Clean | Mean Wrong-Pred Confidence |
| :--- | :---: | :---: | :---: |
| **Baseline CNN** | 45.65% | -52.35 pts | **47.23%** |
| **ResNet50V2** | **57.60%** | **-40.57 pts** | 52.19% |
| **EfficientNet-B0** | 56.74% | -41.65 pts | 53.20% |

### Key Takeaways
* **Efficiency vs. Parameter Count:** `Baseline CNN` achieves **98.00%** clean accuracy while running **4.6× faster** per live frame (`1.871 ms`) than `ResNet50V2` (`8.570 ms`). Meanwhile, `EfficientNet-B0` (`4.10M` params) is slightly slower at `BS=1` than `ResNet50V2` (`23.65M` params) due to fragmented depthwise-separable memory operations on small $64 \times 64$ crops.
* **Transfer Learning for the Long Tail & Weather:** Pretraining improves Rare-5 recall by **+7.67 percentage points** (`95.78%` vs. `88.11%`) and boosts mean Level-4 corruption accuracy by **~12 percentage points**.
* **Silent Overconfidence:** Under severe distribution shift (especially Level-4 Motion Blur at ~67%–71% wrong-prediction confidence), raw softmax probabilities remain poorly calibrated, motivating post-hoc temperature scaling.
* **Spatial Attribution Resolution:** Stopping at $16\times$ downsampling preserves a $4 \times 4$ grid (16 cells of $16 \times 16$ px) in `Baseline CNN` that tightly isolates inner sign symbols, whereas $32\times$ downsampling in `ResNet50V2` and `EfficientNet-B0` collapses feature maps to a coarse $2 \times 2$ grid.

### 🔮 Future Work

While our benchmark demonstrates strong clean accuracy (~98%) and sub-2 ms single-frame latency with our custom `Baseline CNN`, several extensions can further improve real-world autonomous driving safety:

* **End-to-End Traffic Sign Detection & Classification:** Pair a real-time object detector (such as **YOLO**) with our classifier to detect, crop, and classify multiple road signs simultaneously from full-frame dashcam video rather than pre-cropped $64 \times 64$ images.
* **Real-World Multi-Weather Dashcam Benchmarks (CURE-TSR):** Extend evaluation from synthetic single-frame corruptions to natural multi-weather driving videos (e.g., **CURE-TSR**) and add temporal frame-to-frame smoothing across consecutive video frames to stabilize predictions during transient glare, rain, or blur.
* **Corruption-Aware Training & Rare-Class Balancing:** Train with **AugMix**, synthetic Gaussian noise, motion blur, and **Random Erasing / Cutout** alongside class-balanced sampling to close the 40–52 percentage-point accuracy drop under Level-4 severe weather and improve `Baseline CNN` Rare-5 recall (`88.11%`).
* **Confidence Calibration & Safe Fallback Thresholds:** Apply post-hoc **Temperature Scaling** on validation logits and enforce softmax confidence thresholds so vehicles reject overconfident wrong guesses (currently averaging `47.2%–53.2%` overall and up to `~71%` under severe motion blur) and safely alert the driver.
* **Higher-Resolution Attribution & Embedded Quantization:** Test $96 \times 96$ and $128 \times 128$ input resolutions so $32\times$-downsampling backbones (`ResNet50V2` and `EfficientNet-B0`) retain finer spatial grids than $2 \times 2$ for Grad-CAM explainability, and export **FP16 / INT8 TensorRT** engines for edge automotive hardware.


---

## 📂 Notebook Pipeline Structure

```text
Copy of TrafficSignRecognition_date_12/13/2026.ipynb
├── Module 0 (Cell 0.1)       : Mount Google Drive & symlink persistent results/ directory
├── Module 1 (Cells 1.1–1.5)  : Seed locking (42), GTSRB download, leak-free GroupShuffleSplit,
│                               cached tf.data pipelines, flip-free augmentation (Figs. 1 & 2)
├── Module 2 (Cells 2.1–2.4)  : Build & train BaselineCNN, ResNet50V2, EfficientNet-B0 (Fig. 3)
├── Module 3 (Cells 3.1–3.4)  : Clean evaluation, Rare-5 recall, confusion pairs & GPU latency (Table I, Fig. 4)
└── Module 4 (Cells 4.1–4.6)  : 5-corruption severity sweep (Levels 1–4), confidence calibration,
                                Grad-CAM overlays (Figs. 4–9), metrics_summary.json & results_package.zip


