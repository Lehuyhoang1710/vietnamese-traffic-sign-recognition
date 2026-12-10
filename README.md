<div align="center">

# 🚦 Real-Time Vietnamese Traffic Sign Detection & Recognition (YOLOv11)

**An End-to-End Deep Learning Computer Vision System for Automated Vietnamese Road Sign Localization and Classification under Real-World Conditions**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Inference-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

[Overview](#-overview) •
[System Pipeline](#-system-pipeline) •
[Dataset & Preprocessing](#-dataset--preprocessing) •
[Experimental Results](#-experimental-results--model-comparison) •
[Error Analysis](#-error-analysis) •
[Quickstart](#-quickstart)

</div>

---

## 📖 Overview

Accurate Traffic Sign Recognition (TSR) is a foundational perception module for **Advanced Driver-Assistance Systems (ADAS)**, autonomous vehicles, and intelligent traffic monitoring. While standard detectors perform well on European or Chinese benchmarks (e.g., GTSRB, TT100K), **Vietnamese urban and highway environments** introduce unique visual challenges: dense background clutter, weather degradation (rain, glare, low-light night conditions), motion blur, non-uniform sign placement, and small distant targets.

This repository presents an end-to-end **YOLOv11-based Vietnamese Traffic Sign Detection & Recognition** pipeline trained and evaluated on a curated **7,999-image dataset across 17 Vietnamese traffic sign classes**—achieving **99.2% mAP@0.5** and **89.0% mAP@0.5:0.95** while keeping the deployed model footprint at just **5.5 MB** for real-time edge inference.

![Vietnamese Traffic Sign Detection Demo](assets/demo_detection.jpg)

---

## 🏗️ System Pipeline

```mermaid
flowchart LR
    A[📷 Raw Road Imagery<br/>7,999 RGB Images / 17 Classes] --> B[Standardization<br/>Resize 640×640 + Normalize 0..1]
    B --> C[Train-Only Augmentation<br/>Flip, Rotation, Brightness, Scale]
    C --> D[YOLOv11 Architecture<br/>Backbone • Neck • Multi-Scale Head]
    D --> E[Benchmark & Error Analysis<br/>YOLOv11 vs. YOLOv8 Baseline]
    E --> F[⚡ Real-Time Inference CLI<br/>Image / Folder / Dashcam / Webcam]

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style D fill:#0f172a,stroke:#00ffff,color:#fff
    style E fill:#064e3b,stroke:#10b981,color:#fff
    style F fill:#312e81,stroke:#818cf8,color:#fff