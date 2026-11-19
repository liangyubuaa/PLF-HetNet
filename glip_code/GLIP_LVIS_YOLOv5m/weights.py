from __future__ import annotations
import sys,importlib
from pathlib import Path
import torch
from torch import nn
from .labels import COCO_CLASSES

def load_yolov5_checkpoint(checkpoint_path: str | Path, device: torch.device) -> nn.Module:

    checkpoint_path = Path(checkpoint_path)
    repo_root = Path(__file__).resolve().parents[2]
    yolov5_root = repo_root / "yolov5"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("YOLOv5m checkpoint missing: " + str(checkpoint_path))
    if not (yolov5_root / "models/yolo.py").is_file():
        raise FileNotFoundError("YOLOv5 source checkout missing: " + str(yolov5_root))
    saved_modules = {
        name: module
        for name, module in list(sys.modules.items())
        if name == "models" or name.startswith("models.")
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(yolov5_root))
    try:
        importlib.import_module("models.yolo")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model = ckpt.get("ema") or ckpt.get("model") if isinstance(ckpt, dict) else ckpt
        yaml = getattr(model, "yaml", {})
        if abs(float(yaml.get("depth_multiple", -1)) - 0.67) > 0.01 or abs(float(yaml.get("width_multiple", -1)) - 0.75) > 0.01:
            raise ValueError("This experiment requires a YOLOv5m checkpoint")
        if int(yaml.get("nc", len(COCO_CLASSES))) != len(COCO_CLASSES):
            raise ValueError("YOLOv5m checkpoint must use LVIS-F100 classes")
        model = model.float().to(device)
        model.eval()
    finally:
        try:
            sys.path.remove(str(yolov5_root))
        except ValueError:
            pass
        for name in [n for n in list(sys.modules) if n == "models" or n.startswith("models.")]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
    return model

def infer_yolo_feature_channels(yolo_model: nn.Module, image_size: int, device: torch.device) -> list[int]:

    from .adapters import YOLOv5IntermediateAdapter

    adapter = YOLOv5IntermediateAdapter(yolo_model, conf_threshold=1.1, force_eval=True, detach_outputs=True)
    with torch.no_grad():
        outputs = adapter(torch.zeros(1, 3, image_size, image_size, device=device))
    return [feature.size(1) for feature in outputs["yolo_feature_maps"]]

load_yolo_checkpoint = load_yolov5_checkpoint
