# 🚗 Intelligent Vehicle Classification System

A robust, offline-capable vehicle classification pipeline built using **EfficientNet-B0** and **PyTorch**. The system features a modern Tkinter GUI, a confidence-aware decision layer, and a specialized heuristic for high-priority vehicle detection (Ambulances).

---

## ✨ Key Features

*   **⚡ High-Performance CNN:** Transfer learning using `EfficientNet-B0` architecture for state-of-the-art accuracy.
*   **🎨 Dynamic GUI:** Interactive dark-mode dashboard with real-time probability animations and results display.
*   **⚖️ Confidence Decision Layer:** Automatically labels results as:
    *   🟢 **High Confidence** (≥ 85%)
    *   🟡 **Needs Review** (65% - 85%)
    *   🔴 **Uncertain** (< 65%)
*   **🚑 Ambulance Heuristic:** Specialized pixel-level detection to boost confidence for ambulances using color-space analysis.
*   **🔄 Robust Training:** Includes heavy data augmentation (Rotation, Color Jitter, Affine) and class-weighted loss functions.

---

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/vehicle-classification-system.git
    cd vehicle-classification-system
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Setup Dataset:**
    Place your images in `dataset/train` and `dataset/val` following the folder structure below.

---

## 📂 Project Structure

```text
├── dataset/
│   ├── train/ (ambulance, bike, bus, car, truck)
│   └── val/   (ambulance, bike, bus, car, truck)
├── results/      # Training plots and evaluation JSON
├── app.py        # Main GUI Application
├── train.py      # Training & Evaluation Script
├── predict.py    # Inference & Decision Layer Logic
├── requirements.txt
└── vehicle_model.pth  # Trained Model Weights
```

---

## 🚀 How to Use

### 1. Training the Model
To start training the CNN on your dataset:
```bash
python train.py
```
*Note: The script outputs training results and confusion matrices to the `results/` folder.*

### 2. Launching the GUI
Run the interactive dashboard to classify images via a visual interface:
```bash
python app.py
```

### 3. Command Line Prediction
For quick single-file inference:
```bash
python predict.py path/to/image.jpg
```

---

## 📊 Technical Details

*   **Architecture:** EfficientNet-B0 (pretrained on ImageNet)
*   **Input Resolution:** 224x224 pixels
*   **Loss Function:** Weighted Cross-Entropy (3.0x weight for Ambulances)
*   **Optimizer:** Adam with Cosine Annealing Learning Rate scheduling.

---

## 📝 License
This project is licensed under the MIT License - see the LICENSE file for details.
