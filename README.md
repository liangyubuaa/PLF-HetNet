# PLF-HetNet: Proposal-Level Fusion of Heterogeneous Networks for Remote Sensing Object Detection

Official code repository for **PLF-HetNet** (*Proposal-Level Fusion of Heterogeneous Networks for Remote Sensing Object Detection*).

PLF-HetNet combines a task-adapted lightweight convolutional detector (YOLOv5/v8/v11) with a frozen vision–language foundation detector (LAE-DINO, Grounding DINO, or GLIP) at the proposal level. Both detectors are kept frozen during fusion training, requiring only ~4.0–4.2M newly added trainable parameters to recover objects missed by either model while suppressing false positives and category confusion across remote sensing (DIOR, DOTA-v2.0 HBB) and natural-image (COCO 2017, LVIS-F100) benchmarks.

## Framework

PLF-HetNet consists of three parts:
1. **Heterogeneous Networks**: a task-adapted lightweight detector providing proposals, category priors, and multiscale intermediate feature maps, paired with a frozen foundation detector providing complementary proposals and region–text token responses (with optional prior-guided prompt reordering during online inference).
2. **Multi-Source Proposal Coordination Module**: optionally calibrates lightweight proposal reliability, aligns foundation token responses to the target category space via a semantic extraction component, associates overlapping proposals while retaining single-branch detections via **Cross-Model Complementary Proposal Aggregation (CMCPA)**, and extracts proposal-level visual features via a **Region Feature Encoder (RFE)**.
3. **Feature Fusion Module**: integrates RoI, All Lightweight, Union Prior, and Semantic tokens through semantics-guided cross-attention, a Transformer encoder, pooling, and gated prediction heads to refine classification, bounding-box coordinates, and confidence scores.

![PLF-HetNet framework](assets/framework.png)

## Experimental Results

The table below reports paper results for the six detector combinations corresponding directly to the code directories provided in this repository (all metrics in %). Across all 18 evaluated combinations in the paper, PLF-HetNet outperforms both constituent detectors on the primary metric of each dataset, reaching up to **88.34% mAP50** on DIOR (`YOLOv11s + LAE-DINO`), **59.36% mAP50:95** on DOTA-v2.0 HBB (`YOLOv11s + LAE-DINO`), **52.98% mAP50:95** on COCO 2017 (`YOLOv11m + Grounding DINO`), and **40.97% mAP** on LVIS-F100 (`YOLOv8m + GLIP`).

| Dataset | Detector Combination | Primary Metric | PLF-HetNet (ours) |
|---|---|---|---:|
| DIOR | YOLOv5s + LAE-DINO | mAP50 | 87.93 |
| DOTA-v2.0 HBB | YOLOv11s + LAE-DINO | mAP50:95 | 59.36 |
| COCO 2017 | YOLOv11m + Grounding DINO | mAP50:95 | 52.98 |
| COCO 2017 | YOLOv11m + GLIP | mAP50:95 | 52.20 |
| LVIS-F100 | YOLOv5m + GLIP | mAP | 36.22 |
| LVIS-F100 | YOLOv11m + Grounding DINO | mAP | 40.61 |

- **DIOR**: 20 categories; 586 evaluation images (3,379 instances) following the LAE-DINO split, with 8,917 training and 2,222 validation images.
- **DOTA-v2.0 HBB**: 18 categories; 874 validation images evaluated in original image coordinates using horizontal bounding boxes.
- **COCO 2017**: 80 categories; 118,287 training and 5,000 validation (`val2017`) images.
- **LVIS-F100**: 100 frequent categories stratified from LVIS v1.0 into relative Tail (33), Medium (34), and Head (33) groups, with 44,768 training and 8,906 validation images.

Each dataset follows its respective evaluation protocol; metrics should not be compared directly across datasets.

## Qualitative Detection Comparisons

Qualitative comparison of ground truth, lightweight detector, foundation detector, and PLF-HetNet on DIOR (`YOLOv5s + LAE-DINO`, image `00626`, top row) and DOTA-v2.0 HBB (`YOLOv11s + LAE-DINO`, image `P1325_0013`, bottom row):

![Qualitative detection comparison on DIOR and DOTA-v2.0 HBB](assets/dior_dota.png)

In the visualization, green indicates true positives (TP), red indicates false positives (FP), yellow indicates objects missed by the corresponding baseline, and purple indicates fusion true positives missed by at least one baseline.

## Code Structure

```text
├── assets/
│   ├── framework.png            # Overall architecture of PLF-HetNet
│   └── dior_dota.png            # Qualitative detection comparisons
├── lae-dino_code/
│   ├── DIOR_v5/                 # DIOR: YOLOv5s + LAE-DINO
│   └── DOTA_v11/                # DOTA-v2.0 HBB: YOLOv11s + LAE-DINO
├── gdino_code/
│   ├── GDINO_COCO_YOLO11m/      # COCO 2017: YOLOv11m + Grounding DINO
│   └── GDINO_LVIS_YOLO11m/      # LVIS-F100: YOLOv11m + Grounding DINO
├── glip_code/
│   ├── GLIP_COCO_YOLO11m/       # COCO 2017: YOLOv11m + GLIP
│   └── GLIP_LVIS_YOLOv5m/       # LVIS-F100: YOLOv5m + GLIP
└── lvis-f100/
    ├── build_lvis_f100.py       # Constructs the stratified LVIS-F100 subset
    └── eval_lvis_f100_longtail.py # Evaluates overall and Tail/Medium/Head mAP
```

## Core Modules

| File | Role in PLF-HetNet |
|---|---|
| `adapters.py` | Wraps lightweight detector outputs and multiscale intermediate feature maps |
| `calibrator.py` | Optional lightweight proposal reliability calibrator (offline post-NMS reliability scoring) |
| `category.py` | Semantic extraction component mapping foundation token responses to target categories |
| `universal_union.py` | CMCPA: cross-model proposal matching and complementary single-branch retention |
| `roi_extractor.py` | Region Feature Encoder (RFE): $7\times 7$ RoIAlign over multiscale lightweight feature maps |
| `fusion.py`, `transformer_fusion.py`, `universal_fusion.py` | Feature fusion module (semantics-guided cross-attention, Transformer encoder, gated heads) |
| `loss.py` | Training objective (classification, IoU-weighted box refinement, soft-IoU focal confidence, auxiliary terms) |
| `experiment.py` | End-to-end model assembly and experiment configuration |
| `labels.py` | Dataset category definitions |

Exact module filenames vary slightly across detector backends.

## Training Configuration

All fusion experiments freeze both constituent detectors and train only the newly added coordination and fusion modules on an NVIDIA RTX 4090 GPU (PyTorch 2.1.2, CUDA 11.8):

- **Optimization**: AdamW, learning rate $10^{-4}$, weight decay $10^{-4}$, 10 epochs, random seed 42.
- **Fusion Architecture**: hidden dimension 256, 8 attention heads (~4.04–4.24M trainable parameters).
- **Input Size & Batch Size**: DIOR (800 px, batch size 4), DOTA-v2.0 HBB (YOLO 1024 px / LAE-DINO 800 px, batch size 4), COCO 2017 and LVIS-F100 (640 px, batch size 8).
- **Loss Hyperparameters**: positive proposal threshold $\text{IoU} \ge 0.50$; primary loss weights $\lambda_{\mathrm{cls}} = 1.0$, $\lambda_{\mathrm{box}} = 5.0$, $\lambda_{\mathrm{conf}} = 1.0$; confidence focal loss $\alpha_{\mathrm{f}} = 0.75$, $\gamma = 2.0$; IoU-stratified positive box weights $w_i \in \{1.0, 2.0, 3.0\}$ for input IoU in $[0.50, 0.70)$, $[0.70, 0.85)$, and $[0.85, 1.00]$ (scaled by $0.5$ for foundation-only proposals).

## Environment Setup

### 1. Base Environment

Reference environment recorded from the remote sensing experiments:

| Component | Reference Version |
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

Grounding DINO and GLIP experiments additionally require the dependencies of their respective upstream detector repositories. Ensure PyTorch, torchvision, CUDA, and MMCV builds are compatible.

```bash
conda create -n plf-hetnet python=3.10.8 -y
conda activate plf-hetnet
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 ultralytics==8.3.0 opencv-python==4.10.0.84
```

Verify the environment:

```bash
python --version
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### 2. Foundation Detectors and Weights

Prepare the corresponding upstream projects, configurations, and pretrained weights:

| Experiment | Required Models & Weights |
|---|---|
| DIOR / DOTA-v2.0 HBB | Task-adapted YOLO (v5s/v8s/v11s), LAE-DINO Swin-T (LAE-1M weights), and BERT weights |
| COCO 2017 / LVIS-F100 + Grounding DINO | Task-adapted YOLO (v5m/v8m/v11m) and Grounding DINO (OGC weights) |
| COCO 2017 / LVIS-F100 + GLIP | Task-adapted YOLO (v5m/v8m/v11m) and GLIP (OG weights) |

### 3. Datasets

- **DIOR**: Prepare images, annotations, and splits using the 20-class category order.
- **DOTA-v2.0 HBB**: Prepare horizontal bounding box annotations using the 18-class category order.
- **COCO 2017**: Prepare `train2017` and `val2017` images and instance annotations.
- **LVIS-F100**: Use `lvis-f100/build_lvis_f100.py` to generate the 100-class stratified subset and category mapping (`mapping.json` for GLIP), and `lvis-f100/eval_lvis_f100_longtail.py` for Tail/Medium/Head evaluation.
