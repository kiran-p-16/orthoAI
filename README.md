# OrthoAI: Multi-Disease Bone Radiograph Diagnostic & Explainable AI System

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Albumentations](https://img.shields.io/badge/Albumentations-1.4+-2A7B9B.svg?style=flat)](https://albumentations.ai)
[![Tests](https://img.shields.io/badge/Pytest-29%2F29%20Passing-success.svg)](#testing--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Final Year Engineering Capstone Project**  
> *An end-to-end deep learning and clinical decision support platform for 4-class bone radiograph screening (**Normal**, **Fracture**, **Osteoporosis**, **Bone Cancer**), featuring aspect-preserving Grad-CAM explainability, hard non-radiographic image rejection, PACS-style visualization, automated PDF reporting, and a domain-specific orthopedic assistant.*

---

## Table of Contents
1. [Problem Statement & Overview](#1-problem-statement--overview)
2. [Target Pathologies & Clinical Triage](#2-target-pathologies--clinical-triage)
3. [Dataset Composition & Preprocessing](#3-dataset-composition--preprocessing)
4. [Model Architecture & Training Pipeline](#4-model-architecture--training-pipeline)
5. [Explainable AI (Grad-CAM) & Spatial Alignment](#5-explainable-ai-grad-cam--spatial-alignment)
6. [Non-Radiographic Safety Gate](#6-non-radiographic-safety-gate)
7. [Clinical UI, PACS Studio & OrthoBot](#7-clinical-ui-pacs-studio--orthobot)
8. [Empirical Evaluation & Known Limitations](#8-empirical-evaluation--known-limitations)
9. [Repository Structure](#9-repository-structure)
10. [Installation & Usage](#10-installation--usage)
11. [REST API Reference](#11-rest-api-reference)
12. [Testing & Verification](#12-testing--verification)
13. [Clinical Disclaimer](#13-clinical-disclaimer)

---

## 1. Problem Statement & Overview

Plain radiography (X-ray) is the primary first-line imaging modality for musculoskeletal trauma, metabolic bone loss, and primary bone neoplasms. In high-volume emergency departments and under-resourced clinics, subtle cortical fractures, diffuse osteopenia, and early osteolytic/osteoblastic lesions can be overlooked or delayed in triage.

**OrthoAI** provides an adjunctive computer-aided screening workflow built around five core components:
1. **4-Class ResNet-50 Classifier** trained with class-balanced inverse-frequency weights and label smoothing (`0.1`).
2. **Grad-CAM Visual Explainability** anchored to `layer4[-1]` with reflection-unpadding alignment so heatmaps map accurately onto arbitrary non-square radiographs.
3. **Dual-Layer Non-Radiographic Guardrail** (HTML5 Canvas pre-check + OpenCV HSV/RGB/contrast verification) that strictly suppresses inference and returns `null` predictions for non-X-ray uploads.
4. **PACS-Style Diagnostic Studio & CDSS** featuring negative contrast inversion, brightness/contrast window leveling, real-time 3×3 Sobel edge filtering, automated triage priority strips, and ReportLab PDF archival export.
5. **OrthoBot Clinical Guide**, a 16-domain rule-and-context-aware orthopedic assistant answering questions on Ottawa rules, bone healing, DEXA T-scores, imaging limits, and next steps.

---

## 2. Target Pathologies & Clinical Triage

| Class | Radiological Hallmarks | Automated CDSS Triage Mapping |
| :--- | :--- | :--- |
| **Normal** | Intact cortical margins, uniform trabecular architecture, preserved joint spaces. | **Routine**: Conservative review; MRI if occult soft-tissue injury is suspected. |
| **Fracture** | Cortical discontinuity, radiolucent fracture lines, fragment displacement, comminution. | **Priority 1 (Urgent)**: Strict non-weight-bearing (NWB), rigid splinting, orthogonal views, orthopedic trauma consult. |
| **Osteoporosis** | Cortical thinning, trabecular rarefaction, reduced radiodensity (osteopenia). | **Priority 2 (Elevated)**: Confirmatory DEXA scan ($T \le -2.5$), FRAX assessment, fall prevention. |
| **Bone_Cancer** | Osteolytic/osteoblastic destruction, moth-eaten margins, periosteal reaction (e.g., Codman's triangle, sunburst matrix). | **Critical**: Expedited orthopedic oncology referral, staging CT/MRI, NWB precaution. |

---

## 3. Dataset Composition & Preprocessing

The current `data/` directory contains **1,819 radiographs** across 4 classes (**1,468 training**, **351 validation**), sourced from Kaggle's *Bone Break Classification* (`pkdarabi/bone-break-classification-image-dataset`), Kaggle's *Osteoporosis Knee X-Ray* (`stevepython/osteoporosis-knee-xray-dataset`), and curated clinical reference radiographs with medical augmentations (horizontal flips, affine rotations, variable CLAHE, gamma shifts):

| Split | Normal | Fracture | Osteoporosis | Bone_Cancer | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** (`data/train`) | 371 | 386 | 361 | 350 | **1,468** |
| **Validation** (`data/val`) | 91 | 93 | 91 | 76 | **351** |

### Preprocessing Pipeline (`src/dataset.py`)
1. **Fast Pre-Downscaling**: Images larger than `512px` on their longest side are resized with `cv2.INTER_AREA` before CLAHE, eliminating a 9.6s/image CPU bottleneck (~1,200× speedup in `BoneXRayDataset.__getitem__`).
2. **CLAHE Contrast Enhancement**: Applied to the $L$-channel in CIE LAB color space (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to normalize exposure across heterogeneous X-ray machines.
3. **Aspect-Ratio Preserving Resize & Reflection Padding**:
   - `A.LongestMaxSize(max_size=224)` preserves bone geometry without anisotropic squashing.
   - `A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_REFLECT)` pads to $224 \times 224$ using reflection borders (matching `src/explainability.py` at inference).
4. **Training Augmentations**: Random horizontal flip ($p=0.5$), affine shift/scale/rotate ($p=0.5$), brightness/contrast jitter ($p=0.3$), and ImageNet normalization.

---

## 4. Model Architecture & Training Pipeline

### Architecture (`src/model.py`)
- **Backbone**: `torchvision.models.resnet50` (`ResNet50_Weights.DEFAULT`) with `backbone.fc` replaced by `nn.Identity()`.
- **Transfer Learning Freeze Scheme**: `conv1`, `bn1`, `layer1`, and `layer2` are frozen for CPU-efficient fine-tuning (`--freeze_early` defaults to `True`); `layer3` and `layer4` are fine-tuned.
- **Classifier Head**:
  $$\mathbf{z} = \mathbf{W}_2 \cdot \operatorname{Dropout}_{0.3}\!\left(\operatorname{ReLU}(\mathbf{W}_1 \mathbf{f} + \mathbf{b}_1)\right) + \mathbf{b}_2$$
  where $\mathbf{f} \in \mathbb{R}^{2048}$, $\mathbf{W}_1 \in \mathbb{R}^{1024 \times 2048}$, and $\mathbf{W}_2 \in \mathbb{R}^{4 \times 1024}$.

### Training Configuration (`src/train.py`)
- **Loss Function**: `nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)` using inverse-frequency class weights:
  $$w_c = \frac{N}{C \cdot N_c}$$
  Label smoothing prevents logit explosion and overconfident 100% probability saturation.
- **Optimizer & Scheduler**: `AdamW` (`lr=3e-4`, `weight_decay=1e-3`), `CosineAnnealingLR` (`eta_min=1e-6`), and gradient clipping (`max_norm=2.0`).

---

## 5. Explainable AI (Grad-CAM) & Spatial Alignment

`GradCAMExplainer` (`src/explainability.py`) hooks `model.backbone.layer4[-1]` via `pytorch-grad-cam`.

Because radiographs are aspect-preserved and reflection-padded to $224 \times 224$, resizing the raw $224 \times 224$ CAM directly onto a non-square image would shift the hotspot. OrthoAI computes the exact padding geometry (`pad_top`, `pad_left`, `h_scaled`, `w_scaled`), slices the active region:

$$L_{\text{active}} = L_{\text{CAM}}\left[\text{pad}_{\text{top}} : \text{pad}_{\text{top}} + H_{\text{scaled}},\; \text{pad}_{\text{left}} : \text{pad}_{\text{left}} + W_{\text{scaled}}\right]$$

and resizes $L_{\text{active}}$ to $(W_{\text{orig}}, H_{\text{orig}})$ before blending ($0.5 / 0.5$) with `cv2.COLORMAP_JET`.

---

## 6. Non-Radiographic Safety Gate

Standard CNNs will assign a class label even to everyday photographs (faces, landscapes, screenshots). OrthoAI enforces a **two-stage hard block**:

1. **Client-Side Canvas Check (`frontend/index.html`)**: Evaluates a $100 \times 100$ canvas sample for mean HSV-like saturation $> 20.0\%$ or inter-channel color delta $> 16.0$, blocking the upload modal and disabling analysis.
2. **Server-Side Verifier (`verify_xray_image` in `src/chatbot.py` + `/api/predict` in `app/main.py`)**:
   - Rejects images with `mean_saturation > 25.0`, `channel_difference > 20.0`, or `contrast_std < 10.0`.
   - When rejected, `/api/predict` **skips model inference completely** and returns `is_valid_xray: false`, `prediction: null`, `probabilities: null`, and `heatmap_base64: null`.

---

## 7. Clinical UI, PACS Studio & OrthoBot

- **Single-Page PACS Dashboard (`frontend/index.html`)**: Drag-and-drop upload, side-by-side original vs. Grad-CAM view, probability bars, confidence ring, session history, and Web Speech API read-aloud.
- **PACS Image Controls**: Negative grayscale inversion, brightness/contrast window leveling, and real-time 3×3 Sobel cortical edge detection.
- **Archival PDF Report (`src/report_generator.py`)**: Generates a structured A4 ReportLab PDF containing patient ID, risk badge, class probabilities, original X-ray, Grad-CAM overlay, and disclaimer.
- **OrthoBot (`src/chatbot.py`)**: Context-aware conversational assistant covering 16 orthopedic and radiological topics (Ottawa rules, fracture morphology, bone healing timelines, DEXA T-scores, osteoarthritis vs. osteoporosis, oncology red flags, X-ray vs. CT vs. MRI, radiation safety, and system usage).

---

## 8. Empirical Evaluation & Known Limitations

### Current Checkpoint Evaluation (`models/best_model.pth`)
Evaluated on the current 351-image validation set (`data/val`, `Epoch 1` checkpoint):

- **Overall Validation Accuracy**: **71.51%** (251 / 351)
- **Macro F1-Score**: **0.6840** | **Weighted F1-Score**: **0.6845**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.9286 | 0.2857 | 0.4370 | 91 |
| **Fracture** | 0.7864 | 0.8710 | 0.8265 | 93 |
| **Osteoporosis** | 0.6496 | 0.9780 | 0.7807 | 91 |
| **Bone_Cancer** | 0.6627 | 0.7237 | 0.6918 | 76 |

### Known Limitations (Transparent Assessment)
1. **Incomplete Multi-Epoch Retraining on Normal Pelvis Data**: The latest 6-epoch training run (`Normal: 371`, including normal pelvis/hip views) was interrupted before Epoch 1 completed, so the saved checkpoint on disk predates the normal-pelvis training addition (resulting in low `Normal` recall of `28.57%`, as normal pelvises and many normal knees still misclassify as `Fracture` or `Osteoporosis`).
2. **Anatomical & Source Confounder Bias**: `Osteoporosis` and `Normal` knees originate largely from one clinic dataset (`stevepython`), while `Fracture` and `Bone_Cancer` lesions come from `pkdarabi` (multi-region web/journal radiographs).
3. **Static `/api/benchmark` Endpoint**: The `/api/benchmark` endpoint currently returns pre-recorded comparison values rather than computing live evaluation metrics from `models/evaluation_metrics.json`.

---

## 9. Repository Structure

```text
OrthoAI/
├── app/
│   ├── __init__.py
│   └── main.py                     # FastAPI server, hot-reload check, /api/predict, /api/chat, /api/generate-report
├── frontend/
│   └── index.html                  # Tailwind clinical dashboard, PACS Sobel/window controls, OrthoBot UI
├── src/
│   ├── __init__.py                 # CLASS_NAMES, IMG_SIZE=224, IMAGENET_MEAN/STD
│   ├── dataset.py                  # BoneXRayDataset, 512px pre-resize CLAHE, BORDER_REFLECT transforms
│   ├── model.py                    # OrthoAIModel (ResNet-50 + MLP head), load_model, save_model
│   ├── train.py                    # Training loop, inverse-freq weights, label_smoothing=0.1, grad clipping
│   ├── explainability.py           # GradCAMExplainer with reflection-unpadding alignment
│   ├── chatbot.py                  # OrthoBot 16-domain clinical NLP engine & verify_xray_image
│   └── report_generator.py         # ReportLab A4 clinical PDF generator
├── scripts/
│   ├── download_dataset.py         # Kaggle dataset downloader & synthetic fallback
│   ├── extract_real_fractures.py   # Zip-stream extractor for pkdarabi fracture archive
│   └── expand_dataset.py           # Radiographic augmentation & class balancing utility
├── tests/
│   ├── test_api.py                 # 11 FastAPI integration tests (incl. non-X-ray suppression)
│   ├── test_dataset.py             # 5 dataset & transform tests
│   ├── test_explainability.py      # 6 Grad-CAM & dimension tests
│   ├── test_model.py               # 4 model architecture & checkpoint tests
│   └── test_report.py              # 3 ReportLab PDF tests
├── models/
│   ├── best_model.pth              # Active ResNet-50 checkpoint
│   └── evaluation_metrics.json     # Historical evaluation output (run src.train to refresh)
├── data/
│   ├── train/                      # 1,468 training images across 4 classes
│   └── val/                        # 351 validation images across 4 classes
├── requirements.txt
└── README.md
```

---

## 10. Installation & Usage

### Prerequisites
- Python 3.10+ (tested on Python 3.12.6 on Windows)

### Setup
```powershell
git clone <your-repo-url>
cd OrthoAI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Training / Re-Training
```powershell
python -u -m src.train --epochs 6 --batch_size 16 --lr 0.0003
```
This saves the best validation checkpoint to `models/best_model.pth` and writes updated metrics to `models/evaluation_metrics.json`.

### Running the Web Application
```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser. (`app/main.py` also automatically hot-reloads `models/best_model.pth` when the checkpoint timestamp changes on disk.)

---

## 11. REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the clinical web dashboard (`frontend/index.html`). |
| `GET` | `/api/health` | Returns server status, `model_loaded` boolean, and compute device (`cpu`/`cuda`/`mps`). |
| `POST` | `/api/predict` | Runs `verify_xray_image`; if valid, runs ResNet-50 + Grad-CAM and returns diagnosis, probabilities, overlays, and CDSS insights. If non-radiograph, returns `prediction: null`. |
| `POST` | `/api/generate-report` | Generates and streams an A4 PDF clinical summary via ReportLab. |
| `POST` | `/api/chat` | Conversational query endpoint for OrthoBot with optional diagnostic context. |
| `GET` | `/api/guide` | Returns OrthoBot procedural walkthrough and quick-reply prompts. |
| `GET` | `/api/benchmark` | Returns comparative architecture benchmark table for the UI modal. |
| `POST` | `/api/reload-model` | Manually triggers hot-reload of `models/best_model.pth`. |

---

## 12. Testing & Verification

Run the full automated test suite:
```powershell
python -m pytest tests/ -v
```
**Latest verified run**: **29 / 29 tests passed** (`tests/test_api.py`, `tests/test_dataset.py`, `tests/test_explainability.py`, `tests/test_model.py`, `tests/test_report.py`).

---

## 13. Clinical Disclaimer

**OrthoAI is an academic research and educational decision-support prototype.** It is not FDA/CE-cleared medical software, has not undergone multi-center clinical trials, and must never be used as a substitute for professional radiological interpretation or physician diagnosis.
