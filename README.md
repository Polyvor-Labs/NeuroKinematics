# NeuroKinematics: Physics-Informed Vision Framework

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Architecture](https://img.shields.io/badge/Architecture-Neuro--Symbolic-purple)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

> **"Bridging the gap between Visual Perception and Physical Causality."**

**NeuroKinematics** is a research implementation of a **Physics-Aware Computer Vision System**. Unlike traditional object detectors that rely solely on visual features (color/texture), this framework integrates **Geometric Abstraction** with **Classical Mechanics** to perform robust real-time trajectory analysis and velocity estimation.

This system demonstrates how embedding physical laws (inertia, momentum) into computer vision pipelines significantly reduces jitter and improves tracking stability in dynamic environments.

---

## 🔬 Research Methodology

This project addresses the **Sim-to-Real** gap in computer vision through a three-stage pipeline:

### 1. Geometric Abstraction (Perception)
Instead of relying on unstable color thresholding (HSV), NeuroKinematics uses **Hough Gradient Transforms** to detect geometric primitives (circles). This makes the system "color-blind" and robust against lighting changes.

### 2. Neuro-Symbolic Inference (Cognition)
A custom Convolutional Neural Network, **PCNS-Net** (Physics-Causal Neuro-Symbolic Network), processes the binary geometric masks. It is trained on synthetic physics data to infer the precise center of mass, filtering out sensor noise.

### 3. Temporal Kinematics (Physics)
A dedicated physics engine maintains a **Temporal History Buffer**. It calculates the derivative of position over time ($\Delta d / \Delta t$) to generate precise velocity vectors and renders a "Ghost Trail" visualization to represent momentum.

---

## 🛠️ Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Polyvor-Labs/NeuroKinematics.git
    cd NeuroKinematics
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Usage

### 1. Real-Time Tracking & Analysis
Run the main engine to process video files. The system will detect circular objects (balls, heads, etc.) and visualize their kinematic properties.
```bash
python neuro_runner.py
```

- Controls:
- Sensitivity: Adjusts the Hough Accumulator threshold.
- R: Start/Restart Analysis & Recording.
- Q: Quit.

### 2. Scientific Evaluation
Run the benchmark script to evaluate the model's accuracy against ground-truth physics simulations.
```bash
python eval.py
```

- Metric: Mean Squared Error (MSE) on Position and Velocity.

### 3. Training (Optional)
To retrain PCNS-Net from scratch:

```bash
python train.py
```

## 📊 Performance Benchmarks

Evaluated on a test set of $N=500$ unseen synthetic samples:

| Metric | Accuracy | Interpretation |
| :--- | :--- | :--- |
| **Position Error** | **~1.72 px** | High precision (< 3% on 64x64 grid). |
| **Velocity Inference** | **~1.70 units** | Consistent momentum tracking. |
| **Throughput** | **30+ FPS** | Real-time performance on standard CPU. |


### 📂 Project Structure

```plaintext
NeuroKinematics/
├── data_gen.py       # Synthetic Physics Simulator
├── model.py          # PCNS-Net Architecture
├── train.py          # Physics-Informed Training Loop
├── eval.py           # Scientific Evaluation Script
├── neuro_runner.py   # Main Application Engine
└── requirements.txt  # Dependencies
```

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## ✍️ Author

**Zahir Hadi Athallah**

*Researching the intersection of Artificial Intelligence and Classical Physics.*

[GitHub](https://github.com/Jahirrrr) • [LinkedIn](https://linkedin.com/in/zahir-hadi-athallah)