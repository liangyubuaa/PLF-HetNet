
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .labels import DIOR_CLASSES


LAE_DIOR_CLASSES = (
    "airplane",
    "airport",
    "groundtrackfield",
    "harbor",
    "baseballfield",
    "overpass",
    "basketballcourt",
    "ship",
    "bridge",
    "stadium",
    "storagetank",
    "tenniscourt",
    "expressway service area",
    "trainstation",
    "expressway toll station",
    "vehicle",
    "golffield",
    "windmill",
    "chimney",
    "dam",
)


def _canonical_class_name(name: str) -> str:
    aliases = {"golffield": "golfcourse"}
    compact = "".join(character for character in name.lower() if character.isalnum())
    return aliases.get(compact, compact)


def _class_permutation(
    source: Sequence[str] = LAE_DIOR_CLASSES,
    target: Sequence[str] = DIOR_CLASSES,
) -> tuple[int, ...]:
    target_lookup = {_canonical_class_name(name): index for index, name in enumerate(target)}
    permutation = tuple(target_lookup[_canonical_class_name(name)] for name in source)
    if len(set(permutation)) != len(target):
        raise ValueError("LAE-DINO and fusion DIOR class spaces are not one-to-one")
    return permutation


LAE_TO_DIOR = _class_permutation()


class LAEDINODetector(nn.Module):

    def __init__(
        self,
        config: str | Path,
        checkpoint: str | Path,
        source_root: str | Path,
        bert_path: str | Path,
        device: str = "cuda:0",
        score_threshold: float = 0.05,
        max_det: int = 300,
    ) -> None:
        super().__init__()
        self.config_path = Path(config).resolve()
        self.checkpoint_path = Path(checkpoint).resolve()
        self.source_root = Path(source_root).resolve()
        self.bert_path = Path(bert_path).resolve()
        for path, description in (
            (self.config_path, "config"),
            (self.checkpoint_path, "checkpoint"),
            (self.source_root, "source tree"),
            (self.bert_path, "BERT weights"),
        ):
            if not path.exists():
                raise FileNotFoundError(f"LAE-DINO {description} missing: {path}")
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        self.score_threshold = float(score_threshold)
        self.max_det = int(max_det)
        self.class_names = LAE_DIOR_CLASSES

        source_text = str(self.source_root)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        from mmengine.config import Config
        from mmdet.apis import DetInferencer

        cfg = Config.fromfile(str(self.config_path))
        cfg.model.language_model.name = str(self.bert_path)
        cfg.test_dataloader.dataset.data_root = str(
            self.source_root.parent / "data" / "LAE-FOD" / "DIOR"
        )
        self.inferencer = DetInferencer(
            model=cfg,
            weights=str(self.checkpoint_path),
            device=device,
            show_progress=False,
        )
        self.model = self.inferencer.model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "label_permutation",
            torch.tensor(LAE_TO_DIOR, dtype=torch.long),
            persistent=False,
        )

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must be RGB [B, 3, H, W]")
        device = images.device
        inputs = [self._to_bgr(image) for image in images]
        predictions = self.inferencer(
            inputs=inputs,
            batch_size=1,
            texts=[self.class_names] * len(inputs),
            custom_entities=True,
            return_datasamples=True,
            no_save_pred=True,
            no_save_vis=True,
        )["predictions"]

        boxes_parts: list[Tensor] = []
        score_parts: list[Tensor] = []
        label_parts: list[Tensor] = []
        batch_parts: list[Tensor] = []
        for batch_index, prediction in enumerate(predictions):
            instances = prediction.pred_instances
            scores = instances.scores.to(device=device, dtype=torch.float32)
            keep = scores >= self.score_threshold
            if keep.any():
                selected_scores = scores[keep]
                order = selected_scores.argsort(descending=True)[: self.max_det]
                selected_scores = selected_scores[order]
                boxes = instances.bboxes[keep][order].to(device=device, dtype=torch.float32)
                height, width = images.shape[-2:]
                scale = boxes.new_tensor((width, height, width, height))
                boxes = (boxes / scale).clamp(0.0, 1.0)
                labels = instances.labels[keep][order].to(device=device, dtype=torch.long)
                labels = self.label_permutation[labels]
            else:
                boxes = images.new_empty((0, 4))
                selected_scores = images.new_empty(0)
                labels = torch.empty(0, dtype=torch.long, device=device)
            boxes_parts.append(boxes)
            score_parts.append(selected_scores)
            label_parts.append(labels)
            batch_parts.append(
                torch.full((len(boxes),), batch_index, dtype=torch.long, device=device)
            )

        boxes = torch.cat(boxes_parts, dim=0)
        scores = torch.cat(score_parts, dim=0)
        labels = torch.cat(label_parts, dim=0)
        batch_indices = torch.cat(batch_parts, dim=0)
        probabilities = self._class_probabilities(scores, labels, len(DIOR_CLASSES))
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "probabilities": probabilities,
            "class_logits": probabilities.clamp_min(1e-6).log(),
            "batch_indices": batch_indices,
        }

    @staticmethod
    def _to_bgr(image: Tensor) -> np.ndarray:
        rgb = (
            image.detach()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return np.ascontiguousarray(rgb[:, :, ::-1])

    @staticmethod
    def _class_probabilities(scores: Tensor, labels: Tensor, num_classes: int) -> Tensor:
        if len(scores) == 0:
            return scores.new_empty((0, num_classes))
        peak = 0.5 + 0.5 * scores.clamp(0.0, 1.0)
        probabilities = (
            ((1.0 - peak) / (num_classes - 1))
            .unsqueeze(1)
            .expand(-1, num_classes)
            .clone()
        )
        probabilities.scatter_(1, labels.unsqueeze(1), peak.unsqueeze(1))
        return probabilities
