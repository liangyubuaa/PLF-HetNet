
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torchvision.ops import box_iou


FEATURE_NAMES = (
    "cls_top1",
    "cls_margin",
    "box_area",
    "log_aspect",
    "center_x",
    "center_y",
    "same_class_max_iou",
    "same_class_neighbor_frac",
    "class_id_norm",
)


def _one_hot_class_probs(
    class_ids: Tensor,
    num_classes: int,
    dtype: torch.dtype,
) -> Tensor:
    probs = torch.zeros(class_ids.numel(), num_classes, dtype=dtype, device=class_ids.device)
    if class_ids.numel() > 0 and num_classes > 0:
        probs.scatter_(1, class_ids.long().view(-1, 1).clamp_(0, num_classes - 1), 1.0)
    return probs


def build_detection_calibration_features(
    boxes: Tensor,
    class_probs: Optional[Tensor] = None,
    class_ids: Optional[Tensor] = None,
    neighbor_iou_threshold: float = 0.3,
) -> Tensor:

    if boxes.ndim != 2 or boxes.size(-1) != 4:
        raise ValueError(f"boxes must be [N, 4], got {tuple(boxes.shape)}")
    boxes = boxes.float()
    num_boxes = boxes.size(0)
    if num_boxes == 0:
        return boxes.new_empty(0, len(FEATURE_NAMES))

    if class_probs is None:
        if class_ids is None:
            raise ValueError("class_probs or class_ids must be provided")
        num_classes = int(class_ids.max().item()) + 1 if class_ids.numel() > 0 else 1
        class_probs = _one_hot_class_probs(class_ids, num_classes=max(1, num_classes), dtype=boxes.dtype)
    else:
        class_probs = class_probs.float()
    if class_probs.ndim != 2 or class_probs.size(0) != num_boxes:
        raise ValueError("class_probs must be [N, C] and align with boxes")

    if class_ids is None:
        class_ids = class_probs.argmax(dim=-1)
    if class_ids.ndim != 1 or class_ids.size(0) != num_boxes:
        raise ValueError("class_ids must be [N] and align with boxes")

    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    w = (x2 - x1).clamp_min(1e-6)
    h = (y2 - y1).clamp_min(1e-6)
    area = (w * h).clamp(0.0, 1.0)
    log_aspect = (w / h).log().clamp(-4.0, 4.0)
    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5

    topk = torch.topk(class_probs, k=min(2, class_probs.size(-1)), dim=-1).values
    cls_top1 = topk[:, 0]
    cls_margin = cls_top1 - topk[:, 1] if topk.size(-1) > 1 else cls_top1

    same_class_max_iou = boxes.new_zeros(num_boxes)
    same_class_neighbor_frac = boxes.new_zeros(num_boxes)
    for cls in class_ids.unique(sorted=True):
        cls_mask = class_ids == cls
        cls_indices = cls_mask.nonzero(as_tuple=False).flatten()
        if cls_indices.numel() <= 1:
            continue
        cls_boxes = boxes[cls_indices]
        ious = box_iou(cls_boxes, cls_boxes)
        ious.fill_diagonal_(0.0)
        same_class_max_iou[cls_indices] = ious.max(dim=1).values
        neighbor_count = (ious >= neighbor_iou_threshold).sum(dim=1).to(boxes.dtype)
        denom = float(max(1, cls_indices.numel() - 1))
        same_class_neighbor_frac[cls_indices] = neighbor_count / denom

    class_id_norm = class_ids.to(boxes.dtype)
    class_id_norm = class_id_norm / max(float(max(int(class_probs.size(-1)) - 1, 1)), 1.0)

    return torch.stack(
        [
            cls_top1,
            cls_margin,
            area,
            log_aspect,
            center_x,
            center_y,
            same_class_max_iou,
            same_class_neighbor_frac,
            class_id_norm,
        ],
        dim=-1,
    )


class DetectionScoreCalibrator(nn.Module):

    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 0) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.net = nn.Linear(input_dim, 1)
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_std", torch.ones(input_dim))

    def set_normalization_stats(self, feature_mean: Tensor, feature_std: Tensor) -> None:
        if feature_mean.shape != (self.input_dim,) or feature_std.shape != (self.input_dim,):
            raise ValueError("normalization stats must match calibrator input_dim")
        self.feature_mean.copy_(feature_mean.detach())
        self.feature_std.copy_(feature_std.detach().clamp_min(1e-6))

    def normalize_features(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.size(-1) != self.input_dim:
            raise ValueError(f"features must be [N, {self.input_dim}]")
        return (features - self.feature_mean) / self.feature_std.clamp_min(1e-6)

    def forward_logits(self, features: Tensor) -> Tensor:
        return self.net(self.normalize_features(features)).squeeze(-1)

    def forward(self, features: Tensor) -> Tensor:
        return self.forward_logits(features).sigmoid()

    def rescore(
        self,
        raw_scores: Tensor,
        features: Tensor,
        alpha: float = 1.0,
        beta: float = 1.0,
        score_floor: float = 0.05,
    ) -> tuple[Tensor, Tensor]:
        probs = self(features).clamp(score_floor, 1.0)
        rescored = raw_scores.clamp_min(1e-6).pow(alpha) * probs.pow(beta)
        return rescored.clamp(0.0, 1.0), probs

    def freeze(self) -> "DetectionScoreCalibrator":
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return self

    def to_checkpoint(self) -> Dict[str, object]:
        return {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "feature_names": list(FEATURE_NAMES),
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Dict[str, object],
        device: Optional[torch.device] = None,
    ) -> "DetectionScoreCalibrator":
        input_dim = int(checkpoint.get("input_dim", len(FEATURE_NAMES)))
        hidden_dim = int(checkpoint.get("hidden_dim", 0))
        model = cls(input_dim=input_dim, hidden_dim=hidden_dim)
        state_dict = checkpoint["state_dict"]
        if not isinstance(state_dict, dict):
            raise ValueError("checkpoint['state_dict'] must be a dict")
        model.load_state_dict(state_dict)
        if device is not None:
            model = model.to(device)
        return model.freeze()


def load_detection_score_calibrator(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> DetectionScoreCalibrator:
    checkpoint = torch.load(Path(checkpoint_path), map_location=device or "cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("calibrator checkpoint must be a dict")
    return DetectionScoreCalibrator.from_checkpoint(checkpoint, device=device)
