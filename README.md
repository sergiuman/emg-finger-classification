# sEMG Finger Flexion Classification System

Reproducing the methodology, 250 ms block signal processing pipeline, two-stage artificial neural network classifier, test protocols (Free, Active, Temporized), and visual feedback interface from:

**"Online classification of electromyographic signals during finger isometric flexion and the role of visual feedback"**  
*Sergiu Man, Sorin Herle, Corrado Cescon, Gheorghe Lazea, Roberto Merletti*

---

## ⚡ Overview

This application provides a complete real-time electromyographic (sEMG) processing environment for finger isometric flexion classification:
- **12 sEMG Channels**: 4 electrode arrays $\times$ 3 single differential channels sampled at **2048 Hz**.
- **4 Force Channels**: Normalized finger force measurements (Index, Middle, Ring, Little finger).
- **DSP Block Processing**: 250 ms sliding window ($N=512$ samples), mean DC offset subtraction, and 12-channel Root Mean Square (RMS) feature extraction.
- **Two-Stage Classifier**:
  - **Stage 1 (FFNN)**: 12 RMS inputs $\rightarrow$ 20 hidden neurons ($\tanh$ activation) $\rightarrow$ 4 linear output neurons.
  - **Stage 2 (Heaviside Perceptron)**: Step thresholding converting continuous outputs into binary vectors `[b0, b1, b2, b3]` representing 5 classes (*Rest*, *Index*, *Middle*, *Ring*, *Little finger*).
- **Paper-Accurate UI (Sections a-h)**:
  - Subject Information Panel & Preset Loader
  - Acquisition & Control (250 ms blocks, 0.25 s refresh rate)
  - Hand visual representation with green target triangles & red classification circles
  - 4 Finger Force meters with 40% MVC target line
  - 4x3 EMG Coloured Bars (RMS Heatmap)
  - Real-Time 12-Channel Raw sEMG Oscilloscope (HTML5 Canvas)
  - Forearm Electrode Placement Map
  - Save Dialog & Protocol Performance Metrics ($T_\delta = T_\alpha + T_\pi + T_\sigma$ delay & ~80% task attainment rate).

---

## 🚀 Getting Started

### 1. Installation

Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Benchmark Datasets

```bash
python3 generate_sample_data.py
```

### 3. Run Pipeline Tests

```bash
python3 test_pipeline.py
```

### 4. Launch the Web Interface

```bash
python3 main.py
```
Or with uvicorn directly:
```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open your browser at: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 📂 Project Structure

```
emg_finger_classification/
├── main.py                    # FastAPI Web Server & API endpoints
├── emg_simulator.py           # Synthetic sEMG & Force signal generator
├── emg_processor.py           # 250 ms block DSP, mean subtraction & RMS extraction
├── emg_classifier.py          # 2-stage FFNN + Heaviside Perceptron classifier
├── generate_sample_data.py    # Script creating Subject 1-6 benchmark datasets
├── test_pipeline.py           # Verification suite
├── requirements.txt           # Python dependencies
├── static/                    # Frontend Web Assets (HTML5, CSS3, JS Scope & Heatmap)
│   ├── index.html
│   ├── style.css
│   └── app.js
└── data/                      # Benchmark datasets for Subjects 1 to 6
```

---

## 📜 Citation

If you use or reference this codebase, please cite the original paper:

```bibtex
@article{man2010online,
  title={Online classification of electromyographic signals during finger isometric flexion and the role of visual feedback},
  author={Man, Sergiu and Herle, Sorin and Cescon, Corrado and Lazea, Gheorghe and Merletti, Roberto},
  year={2010}
}
```
