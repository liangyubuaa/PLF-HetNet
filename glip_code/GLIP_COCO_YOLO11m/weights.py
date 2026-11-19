from __future__ import annotations
import sys,importlib
from pathlib import Path
import torch
from torch import nn
from .labels import COCO_CLASSES

def load_yolo11_checkpoint(checkpoint_path: str | Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    runtime_root = repo_root / "yolov8"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("YOLO11m checkpoint missing: " + str(checkpoint_path))
    if not (runtime_root / "ultralytics/__init__.py").is_file():
        raise FileNotFoundError("Copied Ultralytics runtime missing: " + str(runtime_root))
    sys.path.insert(0, str(runtime_root))
    try:
        import ultralytics
        if runtime_root.resolve() not in Path(ultralytics.__file__).resolve().parents:
            raise RuntimeError("Ultralytics resolves outside the verified runtime")
        from ultralytics import YOLO
        model = YOLO(str(checkpoint_path)).model
        yaml = getattr(model, "yaml", {})
        types = {str(layer[2]) for layer in yaml.get("backbone", [])}
        yaml_name = str(yaml.get("yaml_file", ""))
        medium = yaml.get("scale") == "m" or "yolo11m" in yaml_name.lower()
        if not medium or not {"C3k2", "C2PSA"}.issubset(types) or int(model.model[-1].nc) != 80:
            raise ValueError("This experiment requires COCO80 YOLO11m: " + repr(yaml))
        model = model.float().to(device)
        model.eval()
        model._experiment_yolo_source = str(runtime_root)
        model._experiment_yolo_version = ultralytics.__version__
    finally:
        sys.path.remove(str(runtime_root))
    return model

def infer_yolo_feature_channels(yolo_model: nn.Module, image_size: int, device: torch.device) -> list[int]:

    from .adapters import YOLO11IntermediateAdapter

    adapter = YOLO11IntermediateAdapter(yolo_model, conf_threshold=1.1, force_eval=True, detach_outputs=True)
    with torch.no_grad():
        outputs = adapter(torch.zeros(1, 3, image_size, image_size, device=device))
    return [feature.size(1) for feature in outputs["yolo_feature_maps"]]

load_yolo_checkpoint = load_yolo11_checkpoint
