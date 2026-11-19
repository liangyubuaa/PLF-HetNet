
from __future__ import annotations

import torch
from torch import Tensor, nn


class LAEDINOFeatureAdapter(nn.Module):

    def __init__(self, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.class_proj = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.geometry_proj = nn.Sequential(
            nn.Linear(11, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.semantic_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.class_residual = nn.Linear(hidden_dim, num_classes)
        nn.init.zeros_(self.class_residual.weight)
        nn.init.zeros_(self.class_residual.bias)

    def forward(
        self,
        boxes: Tensor,
        scores: Tensor,
        class_logits: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if boxes.shape != (len(boxes), 4):
            raise ValueError("LAE-DINO boxes must be [N, 4]")
        if scores.shape != (len(boxes),) or class_logits.shape != (
            len(boxes),
            self.num_classes,
        ):
            raise ValueError("LAE-DINO scores and class logits are not aligned")
        probabilities = class_logits.softmax(dim=-1)
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        width = (x2 - x1).clamp_min(1e-6)
        height = (y2 - y1).clamp_min(1e-6)
        geometry = boxes.new_empty((len(boxes), 11))
        geometry[:, 0] = x1
        geometry[:, 1] = y1
        geometry[:, 2] = x2
        geometry[:, 3] = y2
        geometry[:, 4] = 0.5 * (x1 + x2)
        geometry[:, 5] = 0.5 * (y1 + y2)
        geometry[:, 6] = width
        geometry[:, 7] = height
        geometry[:, 8] = width * height
        geometry[:, 9] = width / height
        geometry[:, 10] = scores
        class_token = self.class_proj(probabilities)
        geometry_token = self.geometry_proj(geometry)
        joined = torch.cat((class_token, geometry_token), dim=-1)
        semantic = self.semantic_mlp(joined)
        query = self.query_mlp(joined)
        mapped_logits = class_logits + self.class_residual(semantic)
        mapped_probs = mapped_logits.softmax(dim=-1)
        labels = mapped_probs.argmax(dim=-1)
        return labels, mapped_logits, mapped_probs, semantic, query
