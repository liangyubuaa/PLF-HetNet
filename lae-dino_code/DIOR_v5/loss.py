from __future__ import annotations
from dataclasses import dataclass
from typing import Dict,Sequence
import torch
from torch import Tensor,nn
import torch.nn.functional as F
from torchvision.ops import box_iou

@dataclass
class FusionTargets:
    labels: Tensor
    boxes: Tensor
    confidences: Tensor
    positive_mask: Tensor
    proposal_ious: Tensor
    box_weights: Tensor

def build_fusion_targets(
    yolo_boxes: Tensor,
    yolo_batch_indices: Tensor,
    gt_boxes_per_image: Sequence[Tensor],
    gt_labels_per_image: Sequence[Tensor],
    pos_iou_threshold: float,
    proposal_class_ids: Tensor | None = None,
    class_aware: bool = False,
) -> FusionTargets:

    num_props = yolo_boxes.size(0)
    device = yolo_boxes.device
    labels = torch.zeros(num_props, dtype=torch.long, device=device)
    boxes = yolo_boxes.detach().clone()
    confidences = torch.zeros(num_props, dtype=torch.float32, device=device)
    positive_mask = torch.zeros(num_props, dtype=torch.bool, device=device)
    proposal_ious = torch.zeros(num_props, dtype=torch.float32, device=device)
    box_weights = torch.ones(num_props, dtype=torch.float32, device=device)

    for img_idx, (gt_boxes, gt_labels) in enumerate(zip(gt_boxes_per_image, gt_labels_per_image)):
        prop_mask = yolo_batch_indices == img_idx
        prop_indices = prop_mask.nonzero(as_tuple=False).flatten()
        if prop_indices.numel() == 0 or gt_boxes.numel() == 0:
            continue
        gt_boxes = gt_boxes.to(device)
        gt_labels = gt_labels.to(device)
        ious = box_iou(yolo_boxes[prop_indices], gt_boxes)
        if class_aware:
            if proposal_class_ids is None:
                raise ValueError("class-aware targets require proposal_class_ids")
            same_class = proposal_class_ids[prop_indices, None].long() == gt_labels[None, :].long()
            ious = ious.masked_fill(~same_class, -1.0)
        best_ious, best_gt = ious.max(dim=1)
        best_ious = best_ious.clamp_min(0.0)
        proposal_ious[prop_indices] = best_ious
        pos = best_ious >= pos_iou_threshold
        if pos.any():
            pos_indices = prop_indices[pos]
            pos_ious = best_ious[pos]
            labels[pos_indices] = gt_labels[best_gt[pos]]
            boxes[pos_indices] = gt_boxes[best_gt[pos]]
            confidences[pos_indices] = pos_ious.clamp(0.0, 1.0)
            positive_mask[pos_indices] = True
            box_weights[pos_indices] = torch.where(
                pos_ious >= 0.85,
                torch.full_like(pos_ious, 3.0),
                torch.where(pos_ious >= 0.70, torch.full_like(pos_ious, 2.0), torch.ones_like(pos_ious)),
            )
    return FusionTargets(
        labels=labels,
        boxes=boxes,
        confidences=confidences,
        positive_mask=positive_mask,
        proposal_ious=proposal_ious,
        box_weights=box_weights,
    )

def aligned_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    if boxes1.numel() == 0:
        return boxes1.new_empty(0)
    x11, y11, x12, y12 = boxes1.unbind(dim=-1)
    x21, y21, x22, y22 = boxes2.unbind(dim=-1)
    inter_w = (torch.minimum(x12, x22) - torch.maximum(x11, x21)).clamp_min(0.0)
    inter_h = (torch.minimum(y12, y22) - torch.maximum(y11, y21)).clamp_min(0.0)
    inter = inter_w * inter_h
    area1 = (x12 - x11).clamp_min(0.0) * (y12 - y11).clamp_min(0.0)
    area2 = (x22 - x21).clamp_min(0.0) * (y22 - y21).clamp_min(0.0)
    return inter / (area1 + area2 - inter).clamp_min(1e-6)

class FocalLoss(nn.Module):

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = logits.sigmoid()
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t).pow(self.gamma)
        alpha_weight = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        return (focal_weight * alpha_weight * bce).mean()

class ProposalFusionLoss(nn.Module):

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_box: float = 5.0,
        lambda_conf: float = 1.0,
        lambda_conf_rank: float = 0.0,
        lambda_gd_accept: float = 0.0,
        lambda_gd_rank: float = 0.3,
        lambda_conf_parts: float = 0.2,
        lambda_keep_box: float = 0.5,
        lambda_keep_cls: float = 0.1,
        keep_score_threshold: float = 0.5,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        gd_accept_alpha: float = 0.40,
        gd_accept_gamma: float = 2.5,
        gd_only_box_weight: float = 0.5,
        lambda_quality: float = 1.0,
        lambda_cascade_box: float = 2.0,
    ) -> None:
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.lambda_conf = lambda_conf
        self.lambda_conf_rank = lambda_conf_rank
        self.lambda_gd_accept = lambda_gd_accept
        self.lambda_gd_rank = lambda_gd_rank
        self.lambda_conf_parts = lambda_conf_parts
        self.lambda_keep_box = lambda_keep_box
        self.lambda_keep_cls = lambda_keep_cls
        self.keep_score_threshold = keep_score_threshold
        self.gd_only_box_weight = gd_only_box_weight
        self.lambda_quality = lambda_quality
        self.lambda_cascade_box = lambda_cascade_box
        self.cls_loss = nn.CrossEntropyLoss()
        self.conf_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.gd_accept_loss = FocalLoss(alpha=gd_accept_alpha, gamma=gd_accept_gamma)
        self.box_loss = nn.SmoothL1Loss(reduction="none")

    def forward(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Dict[str, Tensor]:
        if outputs["cls_logits"].numel() == 0:
            zero = outputs["conf_logits"].sum() * 0.0
            return {
                "loss": zero,
                "loss_cls": zero,
                "loss_box": zero,
                "loss_conf": zero,
                "loss_conf_rank": zero,
                "loss_gd_accept": zero,
                "loss_gd_rank": zero,
                "loss_conf_parts": zero,
                "loss_keep_box": zero,
                "loss_keep_cls": zero,
                "loss_quality": zero,
                "loss_cascade_box": zero,
            }

        loss_conf = self.conf_loss(outputs["conf_logits"], targets.confidences.view(-1, 1))
        loss_conf_rank = self._classwise_confidence_ranking_loss(outputs, targets)
        loss_conf_parts = self._confidence_parts_loss(outputs, targets)
        loss_quality = self._quality_loss(outputs, targets)
        loss_gd_accept = self._gd_acceptance_loss(outputs, targets) if self.lambda_gd_accept > 0 else (
            outputs["cls_logits"] * 0
        ).sum()
        loss_gd_rank = self._gd_only_pairwise_ranking_loss(outputs, targets)
        if targets.positive_mask.any():
            pos = targets.positive_mask
            loss_cls = self.cls_loss(outputs["cls_logits"][pos], targets.labels[pos])
            loss_box = self._high_iou_box_loss(outputs["boxes"], targets, outputs)
            loss_cascade_box = self._cascade_box_loss(outputs, targets)
        else:
            loss_cls = outputs["cls_logits"].sum() * 0.0
            loss_box = outputs["boxes"].sum() * 0.0
            loss_cascade_box = outputs["boxes"].sum() * 0.0
        loss_keep_box, loss_keep_cls = self._keep_strong_baseline_losses(outputs, targets)
        total = (
            self.lambda_cls * loss_cls
            + self.lambda_box * loss_box
            + self.lambda_conf * loss_conf
            + self.lambda_conf_rank * loss_conf_rank
            + self.lambda_gd_accept * loss_gd_accept
            + self.lambda_gd_rank * loss_gd_rank
            + self.lambda_conf_parts * loss_conf_parts
            + self.lambda_keep_box * loss_keep_box
            + self.lambda_keep_cls * loss_keep_cls
            + self.lambda_quality * loss_quality
            + self.lambda_cascade_box * loss_cascade_box
        )
        return {
            "loss": total,
            "loss_cls": loss_cls.detach(),
            "loss_box": loss_box.detach(),
            "loss_conf": loss_conf.detach(),
            "loss_conf_rank": loss_conf_rank.detach(),
            "loss_gd_accept": loss_gd_accept.detach(),
            "loss_gd_rank": loss_gd_rank.detach(),
            "loss_conf_parts": loss_conf_parts.detach(),
            "loss_keep_box": loss_keep_box.detach(),
            "loss_keep_cls": loss_keep_cls.detach(),
            "loss_quality": loss_quality.detach(),
            "loss_cascade_box": loss_cascade_box.detach(),
        }

    def _quality_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        zero = (outputs["cls_logits"] * 0).sum()
        quality_logits = outputs.get("quality_logits")
        if quality_logits is None:
            quality_logits = outputs.get("iou_quality_logits")
        if quality_logits is None:
            return zero
        quality_targets = quality_logits.new_zeros(quality_logits.shape)
        if targets.positive_mask.any():
            pos = targets.positive_mask
            refined_iou = aligned_box_iou(outputs["boxes"][pos].detach(), targets.boxes[pos]).clamp(0.0, 1.0)
            quality_targets[pos, 0] = refined_iou
        return F.binary_cross_entropy_with_logits(quality_logits, quality_targets)

    def _high_iou_box_loss(
        self,
        pred_boxes: Tensor,
        targets: FusionTargets,
        outputs: Dict[str, Tensor],
        stage_weight: float = 1.0,
    ) -> Tensor:
        pos = targets.positive_mask
        if not pos.any():
            return pred_boxes.sum() * 0.0
        pred = pred_boxes[pos]
        target = targets.boxes[pos]
        iou = aligned_box_iou(pred, target).clamp_min(1e-6)
        l1 = self.box_loss(pred, target).mean(dim=1)
        corner = F.l1_loss(pred, target, reduction="none").mean(dim=1)
        iou_loss = -torch.log(iou)
        high_iou_focus = (1.0 - iou).pow(2)
        weights = targets.box_weights[pos].to(pred.dtype)
        if "proposal_source" in outputs:
            source = outputs["proposal_source"][pos].float()
            weights = weights * torch.where(source == 1.0, self.gd_only_box_weight, 1.0)
        per_box = l1 + 0.5 * corner + 2.0 * iou_loss + high_iou_focus
        return stage_weight * (per_box * weights).sum() / weights.sum().clamp_min(1.0)

    def _cascade_box_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        cascade_boxes = outputs.get("cascade_boxes")
        if cascade_boxes is None or cascade_boxes.numel() == 0:
            return (outputs["boxes"] * 0).sum()
        stage_weights = cascade_boxes.new_tensor([0.6, 1.0])
        if cascade_boxes.size(1) != stage_weights.numel():
            stage_weights = torch.linspace(0.5, 1.0, cascade_boxes.size(1), device=cascade_boxes.device)
        losses = [
            self._high_iou_box_loss(cascade_boxes[:, stage_idx], targets, outputs, float(stage_weights[stage_idx]))
            for stage_idx in range(cascade_boxes.size(1))
        ]
        return torch.stack(losses).sum() / stage_weights.sum().clamp_min(1e-6)

    def _confidence_parts_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        zero = (outputs["cls_logits"] * 0).sum()
        keys = ["objectness_logits", "class_conf_logits", "consistency_logits"]
        if not all(key in outputs for key in keys):
            return zero
        target = targets.confidences.view(-1, 1)
        losses = [self.conf_loss(outputs[key], target) for key in keys]
        return sum(losses) / len(losses)

    def _classwise_confidence_ranking_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        zero = (outputs["conf_logits"] * 0).sum()
        if self.lambda_conf_rank <= 0:
            return zero
        if "proposal_batch_indices" not in outputs or "proposal_class_ids" not in outputs:
            raise ValueError("confidence ranking requires proposal provenance")
        scores = F.logsigmoid(outputs["conf_logits"].flatten())
        scores = scores + outputs["cls_logits"].log_softmax(-1).max(-1).values
        batch_indices = outputs["proposal_batch_indices"]
        class_ids = outputs["proposal_class_ids"].long()
        quality = targets.proposal_ious.detach().clamp(0.0, 1.0)
        losses = []
        for batch_id in batch_indices.unique(sorted=True):
            image_mask = batch_indices == batch_id
            for class_id in class_ids[image_mask].unique(sorted=True):
                mask = image_mask & class_ids.eq(class_id)
                if int(mask.sum()) < 2:
                    continue
                group_quality = quality[mask]
                quality_delta = group_quality[:, None] - group_quality[None, :]
                pairs = (group_quality[:, None] >= 0.5) & (quality_delta >= 0.05)
                if not pairs.any():
                    continue
                group_scores = scores[mask]
                score_delta = group_scores[:, None] - group_scores[None, :]
                weights = quality_delta[pairs]
                losses.append((F.softplus(-score_delta[pairs]) * weights).sum() / weights.sum().clamp_min(1e-6))
        if not losses:
            return zero
        return torch.stack(losses).mean()

    def _gd_only_pairwise_ranking_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        zero = (outputs["cls_logits"] * 0).sum()
        if "gd_rank_logits" not in outputs or "proposal_source" not in outputs:
            return zero
        gd_only = outputs["proposal_source"].eq(1)
        if not gd_only.any():
            return zero
        scores = outputs["gd_rank_logits"].flatten()
        if "yolo_batch_indices" in outputs:
            batch_indices = outputs["yolo_batch_indices"]
        else:
            batch_indices = torch.zeros_like(outputs["proposal_source"])
        losses = []
        for batch_id in batch_indices[gd_only].unique(sorted=True):
            mask = gd_only & (batch_indices == batch_id)
            pos = mask & targets.positive_mask
            neg = mask & ~targets.positive_mask
            if not pos.any() or not neg.any():
                continue
            pos_scores = scores[pos]
            neg_scores = scores[neg]

            losses.append(F.softplus(neg_scores[:, None] - pos_scores[None, :]).mean())
        if not losses:
            return zero
        return torch.stack(losses).mean()

    def _gd_acceptance_loss(self, outputs: Dict[str, Tensor], targets: FusionTargets) -> Tensor:
        zero = (outputs["cls_logits"] * 0).sum()
        if "gd_accept_logits" not in outputs or "proposal_source" not in outputs:
            return zero
        gd_only_mask = outputs["proposal_source"].eq(1)
        if not gd_only_mask.any():
            return zero
        gd_targets = targets.confidences[gd_only_mask].view(-1, 1)
        return self.gd_accept_loss(outputs["gd_accept_logits"][gd_only_mask], gd_targets)

    def _keep_strong_baseline_losses(
        self,
        outputs: Dict[str, Tensor],
        targets: FusionTargets,
    ) -> tuple[Tensor, Tensor]:
        zero = (outputs["cls_logits"] * 0).sum()
        if "yolo_scores" not in outputs or "yolo_boxes" not in outputs:
            return zero, zero

        yolo_scores = outputs["yolo_scores"].flatten()
        reliable_box = targets.positive_mask & (yolo_scores >= self.keep_score_threshold)
        if "proposal_source" in outputs:
            reliable_box = reliable_box & outputs["proposal_source"].eq(0)

        if reliable_box.any():
            loss_keep_box = self.box_loss(outputs["boxes"][reliable_box], outputs["yolo_boxes"][reliable_box].detach()).mean()
        else:
            loss_keep_box = zero

        if "yolo_cls_logits" not in outputs:
            return loss_keep_box, zero

        reliable_cls = reliable_box
        if "yolo_class_ids" in outputs:
            reliable_cls = reliable_cls & (outputs["yolo_class_ids"].long() == targets.labels.long())

        if reliable_cls.any():
            target_probs = outputs["yolo_cls_logits"][reliable_cls].detach().softmax(dim=-1)
            loss_keep_cls = torch.nn.functional.kl_div(
                outputs["cls_logits"][reliable_cls].log_softmax(dim=-1),
                target_probs,
                reduction="batchmean",
            )
        else:
            loss_keep_cls = zero

        return loss_keep_box, loss_keep_cls
