
from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from torchvision.ops import roi_align


class YOLOFeatureRoIExtractor(nn.Module):

    def __init__(
        self,
        in_channels: Union[int, Sequence[int]],
        hidden_dim: int,
        roi_size: int = 7,
        num_levels: int = 2,
        out_channels: int | None = None,
        box_format: str = "xyxy",
        normalized_boxes: bool = True,
    ) -> None:
        super().__init__()
        if box_format not in {"xyxy", "cxcywh"}:
            raise ValueError("box_format must be 'xyxy' or 'cxcywh'")
        if isinstance(in_channels, int):
            self.in_channels_per_level = [in_channels] * num_levels
        else:
            self.in_channels_per_level = list(in_channels)
            if len(self.in_channels_per_level) != num_levels:
                raise ValueError("len(in_channels) must equal num_levels")
        self.in_channels = self.in_channels_per_level[0]
        self.total_in_channels = sum(self.in_channels_per_level)
        self.out_channels = out_channels or self.in_channels
        self.hidden_dim = hidden_dim
        self.roi_size = roi_size
        self.num_levels = num_levels
        self.box_format = box_format
        self.normalized_boxes = normalized_boxes

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.token_proj = nn.Linear(self.total_in_channels, hidden_dim)
        self.feature_fuse = nn.Conv2d(self.total_in_channels, self.out_channels, kernel_size=1)

    def forward(
        self,
        feature_maps: Sequence[Tensor],
        boxes: Tensor,
        batch_indices: Tensor,
        image_size: Tuple[int, int],
    ) -> tuple[Tensor, Tensor]:

        if len(feature_maps) < self.num_levels:
            raise ValueError(f"expected at least {self.num_levels} feature maps")
        if boxes.ndim != 2 or boxes.size(-1) != 4:
            raise ValueError(f"boxes must be [N, 4], got {tuple(boxes.shape)}")
        if batch_indices.ndim != 1 or batch_indices.size(0) != boxes.size(0):
            raise ValueError("batch_indices must be [N] and match boxes")

        num_boxes = boxes.size(0)
        if num_boxes == 0:
            device = feature_maps[0].device
            dtype = feature_maps[0].dtype
            return (
                torch.empty(
                    0,
                    self.out_channels,
                    self.roi_size,
                    self.roi_size,
                    device=device,
                    dtype=dtype,
                ),
                torch.empty(0, self.hidden_dim, device=device, dtype=dtype),
            )

        rois = self._make_rois(boxes, batch_indices, image_size)
        roi_per_level = []
        image_h, image_w = image_size
        for fmap, expected_channels in zip(feature_maps[: self.num_levels], self.in_channels_per_level):
            if fmap.ndim != 4:
                raise ValueError(f"feature map must be [B, C, H, W], got {tuple(fmap.shape)}")
            if fmap.size(1) != expected_channels:
                raise ValueError(f"expected C={expected_channels}, got C={fmap.size(1)}")
            spatial_scale = float(fmap.size(-1)) / float(image_w)
            roi_per_level.append(
                roi_align(
                    fmap,
                    rois,
                    output_size=(self.roi_size, self.roi_size),
                    spatial_scale=spatial_scale,
                    sampling_ratio=-1,
                    aligned=True,
                )
            )

        concat = torch.cat(roi_per_level, dim=1)
        pooled = self.avg_pool(concat).flatten(1)
        roi_tokens = self.token_proj(pooled)
        roi_features = self.feature_fuse(concat)
        return roi_features, roi_tokens

    def _make_rois(
        self,
        boxes: Tensor,
        batch_indices: Tensor,
        image_size: Tuple[int, int],
    ) -> Tensor:
        boxes_xyxy = self._to_xyxy(boxes)
        if self.normalized_boxes:
            image_h, image_w = image_size
            scale = boxes_xyxy.new_tensor([image_w, image_h, image_w, image_h])
            boxes_xyxy = boxes_xyxy * scale
        rois = torch.cat([batch_indices.to(boxes.device, boxes.dtype).unsqueeze(1), boxes_xyxy], dim=1)
        return rois

    def _to_xyxy(self, boxes: Tensor) -> Tensor:
        if self.box_format == "xyxy":
            return boxes
        cx, cy, w, h = boxes.unbind(dim=-1)
        half_w = w * 0.5
        half_h = h * 0.5
        return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1)
