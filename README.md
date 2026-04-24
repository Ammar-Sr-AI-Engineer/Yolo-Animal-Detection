# YOLOv11 Animal & Object Detection — End-to-End Pipeline

> **Prepared by Ammar Nasir**
> GitHub: [AmmarNasirEngr](https://github.com/AmmarNasirEngr/Yolo-Animal-Detection) · [Open in Colab](https://colab.research.google.com/github/AmmarNasirEngr/Yolo-Animal-Detection/blob/main/Yolo_Animal_Detection.ipynb)

---

## Overview

This project delivers a complete, production-ready pipeline for training, evaluating, and deploying a **YOLOv11 object detection model** using the [Ultralytics](https://docs.ultralytics.com/) framework inside Google Colab. It walks through every stage — from raw dataset ingestion to multi-format model export — with clear code, visualizations, and real-world validation metrics.

The pipeline achieves **71.4% mAP50** and **52.4% mAP50-95** on the COCO8 validation set after just 10 training epochs on CPU, demonstrating that meaningful detection performance is accessible without specialized hardware.

---

## Project Workflow

### Step 1 — Environment Setup

- Google Drive is mounted for persistent storage of weights, logs, and exported models.
- A dedicated `yolo_workspace/` directory is created in Drive to keep all artefacts organized.
- Core dependencies are installed:
  - `ultralytics` — model training and inference
  - `wandb` *(optional)* — experiment tracking and dashboard
  - `roboflow` *(optional)* — cloud dataset management

### Step 2 — Dataset Preparation (COCO8)

- The lightweight **COCO8** dataset (8 images, 80 COCO classes) is downloaded from the Ultralytics assets repository via `wget` and extracted to `/content/dataset/`.
- A `data.yaml` configuration file is programmatically generated, specifying:
  - Dataset root path
  - Train / validation image directories
  - All 80 COCO class names
  - `nc: 80` (number of classes)

### Step 3 — Dataset Validation & Visualization

- `data.yaml` is loaded with PyYAML and its configuration (class count, names, split paths) is printed for verification.
- A `visualize_samples()` function reads random training images with OpenCV and renders them in a matplotlib grid — a quick sanity-check that the dataset is correctly wired up.

### Step 4 — Model Training

A **YOLOv11n (nano)** model is initialized with official pre-trained weights (`yolo11n.pt`) and fine-tuned with the following configuration:

| Parameter | Value |
|-----------|-------|
| Epochs | 10 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Device | CPU |
| Optimizer | Auto (AdamW) |
| Initial LR | 0.01 |
| Weight decay | 0.0005 |
| Momentum | 0.937 |
| Early stopping patience | 50 epochs |
| Random seed | 42 |

**Data augmentation applied:** HSV jitter, horizontal flip (p=0.5), translation, and scale variation.

Training artefacts — checkpoints, plots, and logs — are saved directly to Google Drive under `yolo_workspace/runs/custom_training/`.

### Step 5 — Training Monitoring

- `results.png` is displayed to show loss and metric curves at a glance.
- `results.csv` is loaded into a pandas DataFrame for tabular inspection.
- Three custom matplotlib subplots are generated:
  1. **Training Loss** — box loss + classification loss over epochs
  2. **Validation mAP** — mAP50 and mAP50-95 over epochs
  3. **Precision & Recall** — per-epoch precision and recall curves

### Step 6 — Model Evaluation

The best checkpoint (`best.pt`) is evaluated against the validation split using `conf=0.25` and `iou=0.45`.

#### Overall Results

| Metric | Score |
|--------|-------|
| mAP50-95 | **0.524** |
| mAP50 | **0.714** |
| Precision | **0.708** |
| Recall | **0.683** |

#### Per-Class Results

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| All (avg) | 0.708 | 0.683 | 0.714 | 0.524 |
| person | 0.750 | 0.600 | 0.674 | 0.371 |
| dog | 1.000 | 1.000 | 0.995 | 0.796 |
| horse | 1.000 | 1.000 | 0.995 | 0.710 |
| elephant | 0.500 | 0.500 | 0.622 | 0.373 |
| umbrella | 1.000 | 1.000 | 0.995 | 0.895 |
| potted plant | 0.000 | 0.000 | 0.000 | 0.000 |

> **Note:** `potted plant` has zero detections — expected given COCO8's tiny validation split (4 images, 17 instances). More epochs and a larger dataset would resolve underperforming classes.

### Step 7 — Inference on Custom Images

- Custom images are uploaded directly from the local machine using `google.colab.files.upload()`.
- The best model runs inference at `conf=0.25`.
- Detection results — bounding boxes, class labels, and confidence scores — are overlaid on the image and rendered with matplotlib.
- Per-detection confidence percentages are printed to the console.

### Step 8 — Real-Time Webcam Demo *(Optional)*

A JavaScript snippet opens the browser webcam and captures a frame, which is then passed through the model for live detection. Requires explicit browser permission; raises `KeyboardInterrupt` if the user cancels the capture prompt.

### Step 9 — Model Export for Deployment

The trained model is exported to four industry-standard formats:

| Format | Use Case |
|--------|----------|
| **ONNX** | Cross-platform CPU inference, REST APIs |
| **TorchScript** | PyTorch-native serving |
| **TFLite** | Mobile and edge devices (Android, Raspberry Pi) |
| **OpenVINO** | Intel CPU / iGPU optimized inference |

Exported files are saved to Google Drive and can be downloaded directly from the notebook.

---

## Repository Structure

```
Yolo-Animal-Detection/
├── Yolo_Animal_Detection.ipynb   # Main notebook (all 9 steps)
└── README.md                     # This file
```

---

## Requirements

| Library | Purpose |
|---------|---------|
| `ultralytics` | YOLOv11 training, evaluation, and export |
| `opencv-python` | Image loading and visualization |
| `matplotlib` | Plotting training curves and detections |
| `pandas` | Training metrics CSV analysis |
| `PyYAML` | Dataset configuration parsing |
| `torch` | PyTorch backend |
| `wandb` *(optional)* | Experiment tracking |
| `roboflow` *(optional)* | Dataset versioning and download |

Install all at once:

```bash
pip install ultralytics wandb roboflow
```

---

## Quick Start

1. Open the notebook in Google Colab via the badge at the top of this file.
2. Run **Cell 2** to mount Google Drive.
3. Run **Cell 4** to install dependencies.
4. Run **Cells 6–8** to download COCO8 and verify the dataset.
5. Run **Cell 10** to start training (≈ 15–20 min on CPU for 10 epochs).
6. Run **Cells 12–14** to view training curves and evaluate the best model.
7. Run **Cell 16** to upload your own images and test inference.
8. Run **Cell 20** to export the model for deployment.

To train on a **custom dataset**, replace the `data.yaml` path in Step 4 with your own Roboflow or local dataset configuration.

---

## Key Design Decisions

**Why YOLOv11n?** The nano variant offers the fastest inference time and smallest memory footprint — ideal for Colab CPU environments and edge deployment — while still hitting competitive mAP scores on standard benchmarks.

**Why CPU training?** The pipeline is deliberately hardware-agnostic. GPU training (set `device='cuda'`) will cut training time by 5–10×, but the CPU path ensures anyone can run the full pipeline without a paid Colab tier.

**Why COCO8?** It is a minimal 8-image subset of COCO, fast to download and train on, making it ideal for testing the full pipeline end-to-end before scaling to a real dataset.

---

## Results Interpretation

A mAP50 of **0.714** after 10 epochs on a 4-image validation split is a strong baseline. Dog, horse, and umbrella classes reach near-perfect mAP50 (≥0.995), confirming the pre-trained weights transfer well to these categories. Person detection (0.674 mAP50) and elephant detection (0.622 mAP50) reflect the harder intra-class variation in those categories. Scaling to more epochs, larger data, and GPU training will push all classes well above 0.80 mAP50.

---

## License

This project is open-source and available under the [MIT License](https://opensource.org/licenses/MIT).

---

*Prepared by Ammar Nasir — ammarnasir.engr@gmail.com*
