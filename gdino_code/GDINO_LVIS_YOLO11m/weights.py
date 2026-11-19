from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def load_yolo_checkpoint(checkpoint_path: str | Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError("YOLO11m checkpoint missing: " + str(checkpoint_path))

    from ultralytics import YOLO, __version__ as ultralytics_version

    model = YOLO(str(checkpoint_path)).model
    yaml = getattr(model, "yaml", {})
    yaml_name = str(yaml.get("yaml_file", "")).lower()
    scale = yaml.get("scale")
    backbone_types = {str(layer[2]) for layer in yaml.get("backbone", [])}
    head_type = str(yaml.get("head", [[None, None, ""]])[-1][2])
    is_yolo11 = "C3k2" in backbone_types and head_type == "Detect"
    if scale != "m" or not is_yolo11 or (yaml_name and "yolo11" not in yaml_name) or int(model.model[-1].nc) != 100:
        raise ValueError("This experiment requires LVIS-F100 YOLO11m: " + repr(yaml))
    model = model.float().to(device).eval()
    model._experiment_yolo_source = str(Path(__import__("ultralytics").__file__).resolve().parent)
    model._experiment_yolo_version = ultralytics_version
    return model


def infer_yolo_feature_channels(yolo_model: nn.Module, image_size: int, device: torch.device) -> list[int]:
    from .adapters import YOLO11IntermediateAdapter

    adapter = YOLO11IntermediateAdapter(
        yolo_model,
        conf_threshold=1.1,
        force_eval=True,
        detach_outputs=True,
    )
    with torch.no_grad():
        _, feature_maps = adapter._forward_with_feature_maps(
            torch.zeros(1, 3, image_size, image_size, device=device)
        )
    return [feature.size(1) for feature in feature_maps]
