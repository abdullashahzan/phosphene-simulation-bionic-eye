# 🧠 Biologically Plausible Phosphene Simulator for Cortical Visual Prostheses

<p align="center">
  <img src="images/phosphene_simulation_samples.png" alt="Phosphene Simulation Samples" width="800"/>
</p>

<p align="center">
  <a href="https://github.com/abdullashahzan/phosphene-simulation-bionic-eye">
    <img src="https://img.shields.io/badge/GitHub-View%20Repo-brightgreen?style=flat-square&logo=github" alt="GitHub Repo">
  </a>
  <a href="https://colab.research.google.com/drive/YOUR_COLAB_LINK_HERE">
    <img src="https://img.shields.io/badge/Run%20in-Colab-orange?style=flat-square&logo=google-colab" alt="Colab">
  </a>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License">
</p>

---

## 🎯 What Is This?

This is a **biologically plausible phosphene simulator** built in PyTorch for cortical visual prostheses (bionic eyes). It transforms camera images into realistic phosphene patterns that simulate what a patient with a cortical implant would perceive.

This simulator is **fully differentiable** — meaning it can be used in deep learning pipelines to train neural networks to learn optimal phosphene encoding strategies end-to-end.

> **Our Mission:** To help cure blindness through better phosphene encoding. 👁️

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Cortical Magnification** | More detail at the center (fovea), less at edges — matching real brain anatomy |
| **Temporal Dynamics** | Models phosphene decay over time (τ = 0.5s) |
| **Variable Phosphene Shapes** | Circle, horizontal ellipse, vertical ellipse |
| **Fully Differentiable** | Backpropagate through the entire simulator! |
| **Real-time Performance** | ~15ms inference per image |
| **Electrode Failure Simulation** | 10% noise to mimic real hardware |

---

## 🔬 The Science Behind It

### Cortical Magnification

Your brain devotes more processing power to what you're looking at directly (center) than what's in your peripheral vision. We model this with:

```
M(r) = M₀ / (1 + (r/r₀)²)
```

Where `r` is eccentricity (distance from center).

### Temporal Dynamics

Phosphenes don't stay static — they fade over time. We model this with exponential decay:

```
brightness(t) = brightness₀ × e^(-t/τ)
```

### Gaussian Lateral Spread

Electrical stimulation spreads laterally through cortical tissue. We simulate this with a Gaussian blur kernel.

---

## 📊 Results

### Comparison: Basic vs. Biologically Plausible

<p align="center">
  <img src="images/comparison_basic_vs_bio.png" alt="Comparison" width="800"/>
</p>

The heatmap shows where the two simulators differ most — concentrated at the center where cortical magnification has the largest effect.

### Cortical Magnification Effect

<p align="center">
  <img src="images/cortical_magnification_comparison.png" alt="Cortical Magnification" width="600"/>
</p>

As cortical magnification increases: center becomes more detailed, periphery becomes coarser — exactly matching biological reality.

### Performance Benchmark

<p align="center">
  <img src="images/performance_benchmark.png" alt="Performance" width="500"/>
</p>

| Batch Size | Time |
|------------|------|
| 1 | ~15 ms |
| 4 | ~18 ms |
| 8 | ~22 ms |
| 32 | ~60 ms |

**Real-time capable** — can process video at ~60 fps!

---

## 🚀 Getting Started

### Quick Start (Google Colab)

Upload `phosphene_simulator.ipynb` to Google Colab and run all cells — no setup required!

### Local Setup

```bash
# Clone the repository
git clone https://github.com/abdullashahzan/phosphene-simulation-bionic-eye.git
cd phosphene-simulation-bionic-eye

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch numpy matplotlib pillow torchvision
```

### Run the Simulator

```python
import torch
from phosphene_simulator import BiologicallyPlausiblePhospheneSimulator

# Create simulator
simulator = BiologicallyPlausiblePhospheneSimulator(
    grid_size=64,
    cortical_magnification=1.0,
    temporal_decay=0.5,
    noise_level=0.1
)

# Load and process image
image = torch.randn(1, 3, 224, 224)  # or load your own image
phosphene_output = simulator(image)

print(f"Output shape: {phosphene_output.shape}")
```

### Test Differentiation

```python
# Verify gradients work
x = torch.randn(1, 3, 224, 224, requires_grad=True)
y = simulator(x)
loss = y.sum()
loss.backward()

print("✓ Gradients computed successfully!")
```

---

## 📁 Repository Structure

```
phosphene-simulation-bionic-eye/
├── phosphene_simulator.ipynb   # Full working notebook
├── phosphene_paper.pdf         # Research paper
├── research.md                 # Full paper writeup (Markdown)
├── images/
│   ├── phosphene_simulation_samples.png
│   ├── comparison_basic_vs_bio.png
│   ├── cortical_magnification_comparison.png
│   └── performance_benchmark.png
└── README.md
```

---

## 📖 Related Work

This is **Paper 2** of our bionic eye research series. Check out our earlier work:

- **Paper 1:** [Transfer Learning for Phosphene-Based Object Recognition](https://github.com/abdullashahzan/phosphene-transfer-learning-bionic-eye)

---

## 🔬 How It Works (The Pipeline)

```
Input Image (224×224 RGB)
        ↓
    Grayscale
        ↓
Gaussian Blur (σ=2.0) — lateral spread
        ↓
Cortical Magnification — spatial warping
        ↓
Downsample (64×64) — electrode grid
        ↓
Phosphene Generation — apply shapes
        ↓
Temporal Dynamics — decay over time
        ↓
Soft Threshold — differentiable binarization
        ↓
Add Noise — electrode failures
        ↓
Upsample (224×224)
        ↓
Output (RGB phosphene image)
```

---

## 🤝 Contributing

This is an open-source research project. Contributions welcome!

- Fork the repo
- Make improvements
- Submit a pull request

Together we can accelerate bionic eye research! 🚀

---

## 📄 License

MIT License — free to use for any purpose.

---

## 🙏 Acknowledgments

Thanks to the psychophysics community whose patient measurements of phosphene thresholds, decay rates, and morphology made it possible to build this model.

Thanks to the PyTorch developers for building automatic differentiation that actually works with spatial grid sampling.

This simulator builds on our phosphene transfer learning work in Paper 1.

---

## 👨‍🔬 Author

**Abdulla Shahzan**  
Computer Engineering Student  
King Khalid University, Saudi Arabia

- 🌐 [GitHub](https://github.com/abdullashahzan)
- 📧 Email: shahzan@example.com

---

## 🎯 Our Goal

> **Cure blindness through better phosphene encoding.**

Every improvement in simulation brings us closer to helping blind people see. This simulator is one step on that journey.

---

<p align="center">
  Made with ❤️ for the blind community 👁️
</p>