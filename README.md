# CoFuse: Complementary Proposal-Level Fusion of Lightweight and Vision–Language Foundation Detectors for Remote Sensing Object Detection

This repository contains the core proposal-level fusion code for CoFuse. CoFuse combines lightweight object detectors with vision–language foundation detectors, including YOLO paired with LAE-DINO, GroundingDINO, or GLIP. Experiments cover object detection in remote-sensing and natural images.

## Framework

The framework consists of three stages: dual detection, multi-source proposal coordination, and feature fusion and prediction. Outputs from the lightweight and foundation detectors are calibrated and organized into proposals. Regional features, category semantics, and detection priors are then combined to generate final predictions.

![CoFuse framework](assets/framework.png)

## Experimental Results

The table reports results from the paper for detector combinations corresponding to the code directories in this repository. All metrics are percentages.

| Dataset | Detector combination | Metric | Fusion result |
|---|---|---|---:|
| DIOR | YOLOv5s + LAE-DINO | mAP50 | 87.93 |
| DOTA-v2.0 HBB | YOLOv11s + LAE-DINO | mAP50:95 | 59.36 |
| COCO 2017 | YOLOv11m + GroundingDINO | mAP50:95 | 52.98 |
| COCO 2017 | YOLOv11m + GLIP | mAP50:95 | 52.20 |
| LVIS-F100 | YOLOv5m + GLIP | mAP | 36.22 |
| LVIS-F100 | YOLOv11m + GroundingDINO | mAP | 40.61 |

DIOR results are based on 586 evaluation images. DOTA-v2.0 HBB results are based on 874 validation images and evaluated in original image coordinates. COCO 2017 results are based on val2017. LVIS-F100 is a constructed subset of 100 categories. Each dataset uses its own evaluation settings; metrics should not be compared directly across datasets.

## Detection Visualizations

The figure compares ground truth, lightweight detector, foundation detector, and fusion results on DIOR and DOTA-v2.0 HBB. The top row uses YOLOv5s + LAE-DINO; the bottom row uses YOLOv11s + LAE-DINO.

![Detection comparisons on DIOR and DOTA-v2.0 HBB](assets/dior_dota.png)

In the legend, green indicates correct detections, red indicates false positives, yellow indicates objects missed by the corresponding baseline, and purple indicates objects detected by fusion but missed by at least one baseline.

## Code Structure

```text
├── lae-dino_code/
│   ├── DIOR_v5/                 # DIOR experiment code
│   └── DOTA_v11/                # DOTA experiment code
├── gdino_code/
│   ├── GDINO_COCO_YOLO11m/      # COCO: YOLO11m + GroundingDINO
│   └── GDINO_LVIS_YOLO11m/      # LVIS: YOLO11m + GroundingDINO
└── glip_code/
    ├── GLIP_COCO_YOLO11m/       # COCO: YOLO11m + GLIP
    └── GLIP_LVIS_YOLOv5m/       # LVIS: YOLOv5m + GLIP
```

## Core Modules

| File | Purpose |
|---|---|
| `adapters.py` | Adapts detector outputs and intermediate features |
| `calibrator.py` | Calibrates the reliability of detection results |
| `universal_union.py` | Organizes proposals from different detectors |
| `roi_extractor.py` | Extracts region-of-interest features |
| `fusion.py`, `transformer_fusion.py` | Fuse features and detection results |
| `loss.py` | Defines loss functions for the fusion model |
| `experiment.py` | Provides model configuration and experiment-related implementations |
| `labels.py` | Defines dataset categories |

The modules included vary by experiment directory.

## Environment Setup

### 1. Base Environment

The following environment is recorded for the remote-sensing experiments:

| Component | Reference version |
|---|---|
| Python | 3.10.8 |
| PyTorch | 2.1.2 + CUDA 11.8 |
| torchvision | 0.16.2 + CUDA 11.8 |
| Ultralytics | 8.3.0 |
| NumPy | 1.26.4 |
| OpenCV | 4.10.0.84 |
| MMCV | 2.1.0 |
| MMDetection | 3.3.0 |
| MMEngine | 0.10.4 |
| Transformers | 4.42.3 |
| pycocotools | 2.0.11 |
| timm | 1.0.29 |

These versions are a reference from the LAE-DINO remote-sensing experiments. GroundingDINO and GLIP experiments also require the dependencies specified by their respective foundation detector projects. PyTorch, torchvision, CUDA, and MMCV versions must be compatible.

For example, create a Conda environment and install the CUDA 11.8 builds of PyTorch and torchvision:

```bash
conda create -n fusion python=3.10.8 -y
conda activate fusion
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 ultralytics==8.3.0 opencv-python==4.10.0.84
```

Configure the remaining dependencies according to the installation requirements of the relevant foundation detector. Select an MMCV build whose CUDA extensions are compatible with the environment. Use the following commands to check Python, PyTorch, and GPU availability:

```bash
python --version
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### 2. Foundation Detectors and Weights

Prepare the detector projects, configurations, and weights for the selected experiment:

| Experiment | Foundation models to prepare |
|---|---|
| DIOR / DOTA | The corresponding YOLO model, LAE-DINO project and configuration, LAE-DINO weights, and BERT files |
| COCO / LVIS + GroundingDINO | The corresponding YOLO model, GroundingDINO project, configuration, and weights |
| COCO / LVIS + GLIP | The corresponding YOLO model, GLIP project, configuration, weights, and runtime components |

Each experiment also requires fusion weights matching its training configuration. The YOLO model scale, number of classes, and category order must match the experiment dataset.

### 3. Datasets and Configuration

- **DIOR**: Prepare the images, annotations, and experimental splits using the unified 20-class category order.
- **DOTA-v2.0 HBB**: Prepare horizontal bounding box images and annotations using the 18-class category order specified by the experiment.
- **COCO 2017**: Prepare the images and instance annotations, and configure the training and validation dataset paths.
- **LVIS-F100**: Prepare the 100-class dataset, annotations, and category mapping used in the experiments. The GLIP LVIS code reads the corresponding `mapping.json`.

