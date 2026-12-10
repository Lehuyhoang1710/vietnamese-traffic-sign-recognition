<div align="center">

# 🚦 Real-Time Vietnamese Traffic Sign Detection & Recognition (YOLOv11)

**An End-to-End Deep Learning Computer Vision System for Automated Vietnamese Road Sign Localization and Classification under Real-World Conditions**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Inference-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

[Overview](#-overview) •
[Visual Showcase](#-visual-output-showcase) •
[System Pipeline](#-system-pipeline) •
[Dataset & Preprocessing](#-dataset--preprocessing) •
[Benchmark Results](#-experimental-results--model-comparison) •
[Error Analysis](#-error-analysis) •
[Quickstart](#-quickstart)

</div>

---

## 📖 Overview

Accurate Traffic Sign Recognition (TSR) is a foundational perception module for **Advanced Driver-Assistance Systems (ADAS)**, autonomous vehicles, and intelligent traffic monitoring. While standard detectors perform well on European or Chinese benchmarks (e.g., GTSRB, TT100K), **Vietnamese urban and highway environments** introduce unique visual challenges: dense background clutter, weather degradation (rain, glare, low-light night conditions), motion blur, non-uniform sign placement, and small distant targets.

This repository presents an end-to-end **YOLOv11-based Vietnamese Traffic Sign Detection & Recognition** pipeline trained and evaluated on a curated **7,999-image dataset across 17 Vietnamese traffic sign classes**—achieving **99.2% mAP@0.5** and **89.0% mAP@0.5:0.95** while keeping the deployed model footprint at just **5.5 MB** for real-time edge inference.

---

## 📸 Visual Output Showcase

| Real-World Multi-Sign Detection (`YOLOv11`) | 100-Epoch Training & Validation Curves |
| :---: | :---: |
| ![Vietnamese Traffic Sign Detection Demo](assets/demo_detection.jpg) | ![Training Curves](assets/training_curves.png) |
| **Scene Inference:** Multi-class bounding box localization and confidence scoring under real Vietnamese road conditions (`conf = 0.25`). | **Training Stability:** Smooth convergence across `box_loss`, `cls_loss`, and `dfl_loss` over 100 epochs, reaching **99.2% mAP@0.5** without overfitting. |

---

## 🏗️ System Pipeline

```mermaid
flowchart TD
    A[📷 1. Raw Road Imagery<br/>7,999 RGB Images • 17 Vietnamese Sign Classes] --> B[2. Data Standardization<br/>Resize 640×640 + Pixel Normalization 0..1]
    B --> C[3. Train-Only Data Augmentation<br/>Horizontal Flip, Rotation, Brightness/Contrast, Scale]
    C --> D[🧠 4. YOLOv11 Detector Training<br/>100 Epochs • SGD lr=0.001 • Batch Size 16]
    D --> E[📊 5. Evaluation & Error Analysis<br/>YOLOv11 vs. YOLOv8 Baseline on Unseen Test Split]
    E --> F[⚡ 6. Real-Time Inference & Benchmarking CLI<br/>Single Image • Folder • Dashcam Video • Live Webcam]

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style D fill:#0f172a,stroke:#00ffff,color:#fff
    style E fill:#064e3b,stroke:#10b981,color:#fff
    style F fill:#312e81,stroke:#818cf8,color:#fff
```

---

## 📊 Dataset & Preprocessing

* **Dataset Scale & Curation:** **7,999 real-world RGB images** covering **17 Vietnamese traffic sign categories**, annotated and managed via Roboflow across diverse lighting (daylight, shadow, low-light), weather (clear, rainy), and viewing distances.
* **Image Standardization:** All input frames are standardized to **640 × 640 pixels** with RGB intensities normalized from `[0, 255]` to `[0, 1]` for stable gradient convergence.
* **Leak-Free Class-Imbalance Mitigation:** Because real-world road signs exhibit natural frequency imbalance, **train-only data augmentation** (horizontal flipping, slight rotation, brightness/contrast jitter, and multi-scale transformations) is applied exclusively to the training split—boosting minority-class generalization without leaking into validation or test evaluation.

| Dataset Split | Number of Images | Percentage | Purpose |
| :--- | :---: | :---: | :--- |
| **Training Set** | 5,599 | 70% | Model weight optimization & train-only augmentation |
| **Validation Set** | 1,600 | 20% | Hyperparameter tuning & convergence monitoring |
| **Test Set** | 800 | 10% | Unseen final benchmark evaluation |
| **Total** | **7,999** | **100%** | **17 Vietnamese Traffic Sign Classes** |

---

## 📈 Experimental Results & Model Comparison

### 1. Training Configuration
Both **YOLOv11** and the **YOLOv8** baseline were trained under identical hardware and hyperparameter settings on **Google Colab (NVIDIA Tesla T4 GPU)**:

| Parameter | Configuration | Parameter | Configuration |
| :--- | :---: | :--- | :---: |
| **Input Resolution** | `640 × 640` | **Optimizer** | `SGD` (`lr = 0.001`) |
| **Epochs** | `100` | **Confidence Threshold** | `0.25` |
| **Batch Size** | `16` | **NMS IoU Threshold** | `0.50` |

### 2. Quantitative Benchmark (`YOLOv11` vs. `YOLOv8`)

| Model Architecture | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Weights Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8 (Baseline)** | 0.977 | 0.984 | 0.990 | 0.883 | ~6.2 MB |
| **YOLOv11 (Proposed)** | **0.983** | **0.985** | **0.992** | **0.890** | **5.5 MB** |

### 3. Key Takeaways
* **Stronger Localization Tightness:** YOLOv11 outperforms YOLOv8 across all four metrics, improving strict bounding-box localization (**mAP@0.5:0.95**) from `0.883` to **`0.890`** (`+0.7%`) and Precision from `0.977` to **`0.983`**.
* **Compact Edge Footprint:** Achieves near-ceiling detection accuracy while reducing model weight size to **`5.5 MB`** (`weights/best_yolov11.pt`), enabling high-FPS inference on resource-constrained edge devices.

---

## 🔍 Error Analysis

Qualitative failure inspection on the unseen 800-image test split highlights two primary edge cases for future optimization:

| Failure Mode Visualization | Key Observations & Root Causes |
| :---: | :--- |
| ![Error Analysis](assets/error_analysis.jpg) | 1. **Distant / Extreme Small-Scale Signs:** Traffic signs occupying minimal pixel area far down the road occasionally result in missed detections (*False Negatives*) due to limited spatial resolution in deeper feature maps.<br><br>2. **Inter-Class Visual Similarity:** Prohibitory or regulatory signs sharing identical circular red-bordered geometry and similar internal pictograms can experience occasional misclassification under severe motion blur or low illumination. |

*(Full methodology, literature review, and extended visual case studies are documented in [docs/technical_report.pdf](docs/technical_report.pdf).)*

---

## 📂 Repository Structure

```text
vietnamese-traffic-sign-recognition/
├── assets/
│   ├── demo_detection.jpg          # Multi-sign real-world detection sample
│   ├── training_curves.png         # Loss and mAP convergence plots (100 epochs)
│   └── error_analysis.jpg          # Failure mode analysis (small scale & visual similarity)
├── configs/
│   └── data.yaml                   # 17-class YOLO dataset configuration template
├── docs/
│   └── technical_report.pdf        # Complete technical research report
├── notebooks/
│   ├── yolov11_training.ipynb      # YOLOv11 training & evaluation notebook
│   └── yolov8_baseline.ipynb       # YOLOv8 baseline comparison notebook
├── src/
│   ├── detect_signs.py             # Standalone CLI for image, folder, video & webcam inference
│   └── benchmark.py                # Inference latency & FPS benchmarking utility
├── weights/
│   └── best_yolov11.pt             # Fine-tuned YOLOv11 weights (5.5 MB)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Quickstart

### 1. Clone Repository & Install Dependencies
```bash
git clone [https://github.com/Lehuyhoang1710/vietnamese-traffic-sign-recognition.git](https://github.com/Lehuyhoang1710/vietnamese-traffic-sign-recognition.git)
cd vietnamese-traffic-sign-recognition

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Real-Time Traffic Sign Recognition
```bash
# 1. Inference on a single road image
python src/detect_signs.py --source assets/demo_detection.jpg --show

# 2. Batch inference on a folder of test images
python src/detect_signs.py --source path/to/image_folder --conf 0.30

# 3. Real-time inference on a dashcam video
python src/detect_signs.py --source path/to/dashcam.mp4 --conf 0.35 --show

# 4. Live webcam inference
python src/detect_signs.py --source 0 --show
```

### 3. Benchmark Inference Speed
```bash
python src/benchmark.py --weights weights/best_yolov11.pt --imgsz 640 --runs 100
```

---

## 🔮 Future Roadmap

* [ ] **Small-Object Recall Boost:** Integrate a high-resolution **P2 detection head** or **SAHI (Slicing Aided Hyper Inference)** to improve detection of distant roadside signs.
* [ ] **Temporal Tracking & Voice Alerts:** Combine YOLOv11 detections with **ByteTrack** and Vietnamese Text-to-Speech (TTS) warnings for real-time driver assistance.
* [ ] **Embedded Edge Deployment:** Export `best_yolov11.pt` to **ONNX / TensorRT (FP16/INT8)** for low-latency execution on NVIDIA Jetson or automotive edge hardware.