# 🦴 OrthoAI: Intelligent Multi-Disease Bone Diagnostic System

**AI-Powered Bone Disease Diagnostic System Using Deep Learning and Explainable AI**

OrthoAI is a production-ready, end-to-end diagnostic system that classifies bone X-ray images into **4 disease categories** using a fine-tuned ResNet50 model with Grad-CAM visual explanations and automated PDF report generation.

---

## 📋 Target Classes

| Class | Description |
|-------|-------------|
| **Normal** | Healthy bone structure with no abnormalities |
| **Fracture** | Bone fracture detected in the X-ray |
| **Osteoporosis** | Signs of bone density loss / osteoporotic changes |
| **Bone Cancer** | Indicators of bone tumor or malignancy |

---

## 🏗️ Architecture

```mermaid
graph TB
    A[X-Ray Upload] --> B[FastAPI Backend]
    B --> C[Preprocessing<br/>CLAHE + Resize + Normalize]
    C --> D[ResNet50 Backbone<br/>Pretrained ImageNet]
    D --> E[Custom Classifier Head<br/>2048→1024→ReLU→Dropout→4]
    E --> F[Softmax Probabilities]
    D --> G[Grad-CAM Engine<br/>layer4 activation maps]
    G --> H[Heatmap Overlay<br/>COLORMAP_JET blend]
    F --> I[Diagnostic Result]
    H --> I
    I --> J[Web Dashboard<br/>HTML + Tailwind CSS]
    I --> K[PDF Report Generator<br/>ReportLab]
```

---

## 📁 Project Structure

```
OrthoAI/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI backend with predict/report endpoints
├── frontend/
│   └── index.html            # Premium dashboard UI (Tailwind CSS + JS)
├── src/
│   ├── __init__.py           # Shared constants (CLASS_NAMES, IMG_SIZE, etc.)
│   ├── dataset.py            # Module 1: CLAHE preprocessing, augmentation, DataLoader
│   ├── model.py              # Module 2: ResNet50 + custom classification head
│   ├── train.py              # Module 2: Training loop, evaluation, metrics
│   ├── explainability.py     # Module 3: Grad-CAM heatmap generation
│   └── report_generator.py   # Module 4: PDF diagnostic report (ReportLab)
├── scripts/
│   ├── __init__.py
│   └── download_dataset.py   # Dataset download & organization utility
├── tests/
│   ├── __init__.py
│   ├── test_model.py         # Model architecture tests
│   ├── test_dataset.py       # Data pipeline tests
│   ├── test_explainability.py # Grad-CAM tests
│   ├── test_report.py        # PDF generation tests
│   └── test_api.py           # FastAPI endpoint tests
├── models/                   # Saved model checkpoints
├── data/                     # Dataset (train/val splits)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project
cd OrthoAI

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
# Option A: Download from Kaggle (requires kaggle API credentials)
python scripts/download_dataset.py --output_dir data

# Option B: Generate synthetic dataset for testing
python scripts/download_dataset.py --synthetic_only --num_synthetic 60
```

**Manual dataset setup:** Place X-ray images in the following structure:
```
data/
├── train/
│   ├── Normal/
│   ├── Fracture/
│   ├── Osteoporosis/
│   └── Bone_Cancer/
└── val/
    ├── Normal/
    ├── Fracture/
    ├── Osteoporosis/
    └── Bone_Cancer/
```

### 3. Train the Model

```bash
python -m src.train --data_dir data --epochs 25 --batch_size 32 --lr 0.0001 --output_dir models
```

**Training arguments:**
| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `data` | Root dataset directory |
| `--epochs` | `25` | Number of training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `0.0001` | Learning rate (Adam) |
| `--output_dir` | `models` | Checkpoint save directory |
| `--num_workers` | `0` | DataLoader workers |

### 4. Launch the Application

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

### 5. Run Tests

```bash
python -m pytest tests/ -v
```

---

## 🔌 API Reference

### `GET /api/health`
Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "device": "cpu"
}
```

### `POST /api/predict`
Upload an X-ray image for diagnosis.

**Request:** `multipart/form-data` with field `file`

```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@xray_image.png"
```

**Response:**
```json
{
    "prediction": "Fracture",
    "confidence": 0.847,
    "probabilities": {
        "Normal": 0.052,
        "Fracture": 0.847,
        "Osteoporosis": 0.063,
        "Bone_Cancer": 0.038
    },
    "heatmap_base64": "data:image/png;base64,...",
    "original_base64": "data:image/png;base64,..."
}
```

### `POST /api/generate-report`
Generate a downloadable PDF diagnostic report.

**Request:** `multipart/form-data` with fields `file` and optional `patient_id`

```bash
curl -X POST http://localhost:8000/api/generate-report \
  -F "file=@xray_image.png" \
  -F "patient_id=PAT-001" \
  --output report.pdf
```

**Response:** PDF file download

---

## 🧠 Model Architecture

- **Backbone:** ResNet50 (pretrained on ImageNet)
- **Feature extraction:** `model.backbone` outputs 2048-dim feature vector
- **Classification head:**
  ```
  Linear(2048 → 1024) → ReLU → Dropout(0.3) → Linear(1024 → 4)
  ```
- **Optimizer:** Adam (lr=0.0001)
- **Loss:** CrossEntropyLoss
- **Explainability:** Grad-CAM on `layer4[-1]` with JET colormap overlay

---

## 📊 Evaluation Metrics

After training, the system computes:
- **Confusion Matrix** (per-class)
- **Per-class Accuracy**
- **Precision, Recall, F1-Score** (macro and per-class)
- Full classification report saved to `models/evaluation_metrics.json`

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch, torchvision |
| Explainability | pytorch-grad-cam |
| Image Processing | OpenCV, Albumentations, Pillow |
| Backend API | FastAPI, Uvicorn |
| PDF Reports | ReportLab |
| Frontend | HTML5, Tailwind CSS v3, JavaScript |
| Testing | pytest |

---

## 📄 License

This project is for educational and research purposes. Medical AI predictions should always be reviewed by qualified healthcare professionals.
