from __future__ import annotations
from typing import Any,Dict,Optional,Sequence,Union
import torch
from torch import Tensor,nn
import torch.nn.functional as F
from .compat import PreNormTransformerEncoderLayer

class YOLODetectionPriorEncoder(nn.Module):

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        class_embed_dim: Optional[int] = None,
        box_format: str = "xyxy",
    ) -> None:
        super().__init__()
        if box_format not in {"xyxy", "cxcywh"}:
            raise ValueError("box_format must be 'xyxy' or 'cxcywh'")
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.class_embed_dim = class_embed_dim or hidden_dim // 2
        self.box_format = box_format

        self.class_embedding = nn.Embedding(num_classes, self.class_embed_dim)
        self.class_prob_proj = nn.Linear(num_classes, self.class_embed_dim)
        self.geom_proj = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim + self.class_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        boxes: Tensor,
        scores: Tensor,
        class_ids: Optional[Tensor] = None,
        class_probs: Optional[Tensor] = None,
    ) -> Tensor:

        if boxes.ndim != 2 or boxes.size(-1) != 4:
            raise ValueError(f"boxes must be [N, 4], got {tuple(boxes.shape)}")
        if scores.ndim != 1 or scores.size(0) != boxes.size(0):
            raise ValueError("scores must be [N] and match boxes")

        xyxy = self._to_xyxy(boxes)
        x1, y1, x2, y2 = xyxy.unbind(dim=-1)
        w = (x2 - x1).clamp_min(1e-6)
        h = (y2 - y1).clamp_min(1e-6)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        area = w * h
        aspect_ratio = w / h
        geom = torch.stack([cx, cy, w, h, area, aspect_ratio, scores], dim=-1)
        geom_token = self.geom_proj(geom)

        if class_probs is not None:
            if class_probs.ndim != 2 or class_probs.shape != (boxes.size(0), self.num_classes):
                raise ValueError(
                    f"class_probs must be [N, {self.num_classes}], got {tuple(class_probs.shape)}"
                )
            class_token = self.class_prob_proj(class_probs)
        elif class_ids is not None:
            if class_ids.ndim != 1 or class_ids.size(0) != boxes.size(0):
                raise ValueError("class_ids must be [N] and match boxes")
            class_token = self.class_embedding(class_ids.long().clamp(0, self.num_classes - 1))
        else:
            class_token = boxes.new_zeros(boxes.size(0), self.class_embed_dim)

        return self.out_proj(torch.cat([geom_token, class_token], dim=-1))

    def _to_xyxy(self, boxes: Tensor) -> Tensor:
        if self.box_format == "xyxy":
            return boxes
        cx, cy, w, h = boxes.unbind(dim=-1)
        return torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=-1)

class CrossModalTransformerFusion(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        num_dataset_classes: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_box_delta: float = 0.10,
        enable_glip_acceptance: bool = False,
        memory_tokens: int = 2,
        proposal_mode: str = "matched_union",
        disable_box_refinement: Optional[bool] = None,
        fusion_architecture: str = "transformer",
        identity_preserving: bool = False,
        glip_acceptance_cap: Optional[float] = None,
    ) -> None:
        super().__init__()
        if proposal_mode not in {"matched_union", "direct_all"}:
            raise ValueError("proposal_mode must be 'matched_union' or 'direct_all'")
        if fusion_architecture not in {"transformer", "mlp"}:
            raise ValueError("fusion_architecture must be 'transformer' or 'mlp'")
        if glip_acceptance_cap is not None and not 0.0 < float(glip_acceptance_cap) <= 1.0:
            raise ValueError("glip_acceptance_cap must be in (0, 1]")
        self.proposal_mode = proposal_mode
        self.fusion_architecture = fusion_architecture
        self.identity_preserving = bool(identity_preserving)
        self.glip_acceptance_cap = None if glip_acceptance_cap is None else float(glip_acceptance_cap)
        self.hidden_dim = hidden_dim
        self.num_dataset_classes = num_dataset_classes
        self.max_box_delta = max_box_delta
        self.enable_glip_acceptance = enable_glip_acceptance
        self.memory_tokens = memory_tokens
        self.disable_box_refinement = (
            proposal_mode == "direct_all"
            if disable_box_refinement is None
            else bool(disable_box_refinement)
        )
        self.null_glip_semantic = nn.Parameter(torch.zeros(hidden_dim))
        self.null_glip_query = nn.Parameter(torch.zeros(hidden_dim))
        self.null_glip_conf_box = nn.Parameter(torch.zeros(hidden_dim))
        self.image_memory_tokens = nn.Parameter(torch.zeros(memory_tokens, hidden_dim))
        self.source_embedding = nn.Embedding(2, hidden_dim)
        self.conf_box_proj = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.reliability_proj = nn.Sequential(
            nn.Linear(17, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.type_embedding = nn.Parameter(torch.zeros(6, hidden_dim))
        if fusion_architecture == "transformer":
            self.yolo_glip_cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.cross_attn_norm = nn.LayerNorm(hidden_dim)
            encoder_layer = PreNormTransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            memory_layer = PreNormTransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.memory_encoder = nn.TransformerEncoder(memory_layer, num_layers=1)
        else:
            self.candidate_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 6, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.context_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        self.cls_head = nn.Linear(hidden_dim, num_dataset_classes)
        self.box_head = nn.Linear(hidden_dim, 4)
        self.conf_head = nn.Linear(hidden_dim, 1)
        self.yolo_cls_head = nn.Linear(hidden_dim, num_dataset_classes)
        self.yolo_box_head = nn.Linear(hidden_dim, 4)
        self.yolo_conf_head = nn.Linear(hidden_dim, 1)
        self.glip_cls_head = nn.Linear(hidden_dim, num_dataset_classes)
        self.glip_box_head = nn.Linear(hidden_dim, 4)
        self.glip_conf_head = nn.Linear(hidden_dim, 1)
        self.objectness_head = nn.Linear(hidden_dim, 1)
        self.class_conf_head = nn.Linear(hidden_dim, 1)
        self.consistency_head = nn.Linear(hidden_dim, 1)
        self.glip_accept_head = nn.Linear(hidden_dim, 1)
        self.glip_rank_head = nn.Linear(hidden_dim, 1)
        self.iou_quality_head = nn.Linear(hidden_dim, 1)
        self.cascade_box_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim + 4, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 4),
                )
                for _ in range(2)
            ]
        )
        self.cascade_box_scales = (0.15, 0.08)
        self.cls_gate_head = nn.Linear(hidden_dim, 3)
        self.conf_gate_head = nn.Linear(hidden_dim, 3)
        self.box_gate_head = nn.Linear(hidden_dim, 1)
        residual_logit = -5.3 if self.identity_preserving else 12.0
        self.cls_residual_logit = nn.Parameter(torch.tensor(residual_logit))
        self.conf_residual_logit = nn.Parameter(torch.tensor(residual_logit))
        self.quality_residual_logit = nn.Parameter(torch.tensor(residual_logit))
        self.cascade_gate_logits = nn.Parameter(
            torch.full((len(self.cascade_box_heads),), residual_logit)
        )
        self._init_conservative_gates()

    def forward(
        self,
        yolo_prior_tokens: Tensor,
        yolo_roi_tokens: Tensor,
        glip_semantic_tokens: Tensor,
        glip_query_tokens: Tensor,
        glip_boxes: Tensor,
        glip_scores: Tensor,
        matched_glip_indices: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
        yolo_boxes: Optional[Tensor] = None,
        yolo_scores: Optional[Tensor] = None,
        yolo_class_probs: Optional[Tensor] = None,
        yolo_class_ids: Optional[Tensor] = None,
        glip_class_logits: Optional[Tensor] = None,
        glip_class_probs: Optional[Tensor] = None,
        match_scores: Optional[Tensor] = None,
        proposal_source: Optional[Tensor] = None,
        proposal_batch_indices: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:

        num_obj = yolo_prior_tokens.size(0)
        if yolo_roi_tokens.shape != yolo_prior_tokens.shape:
            raise ValueError("yolo_roi_tokens and yolo_prior_tokens must share [N, hidden_dim]")
        direct_all = self.proposal_mode == "direct_all"
        if direct_all:
            if proposal_source is None or proposal_source.size(0) != num_obj:
                raise ValueError("direct_all requires proposal_source [N]")
            valid_mask = proposal_source.eq(1)
            if int(valid_mask.sum()) != glip_semantic_tokens.size(0):
                raise ValueError("direct_all requires one GLIP token per source=1 proposal")
        else:
            if matched_glip_indices is None or matched_glip_indices.ndim != 1 or matched_glip_indices.size(0) != num_obj:
                raise ValueError("matched_glip_indices must be [N]")
            if valid_mask is None or valid_mask.ndim != 1 or valid_mask.size(0) != num_obj:
                raise ValueError("valid_mask must be [N]")

        if num_obj == 0:




            grad_anchor = (
                self.type_embedding.sum()
                + self.cls_head.weight.sum()
                + self.box_head.weight.sum()
                + self.conf_head.weight.sum()
                + self.glip_accept_head.weight.sum()
                + self.glip_rank_head.weight.sum()
                + self.iou_quality_head.weight.sum()
                + self.image_memory_tokens.sum()
                + self.cls_residual_logit
                + self.conf_residual_logit
                + self.quality_residual_logit
                + self.cascade_gate_logits.sum()
            ) * 0.0

            def empty_tensor(*shape: int) -> Tensor:
                return yolo_prior_tokens.new_zeros(*shape) + grad_anchor

            return {
                "fused_tokens": empty_tensor(0, self.hidden_dim),
                "cls_logits": empty_tensor(0, self.cls_head.out_features),
                "boxes": empty_tensor(0, 4),
                "box_deltas": empty_tensor(0, 4),
                "conf_logits": empty_tensor(0, 1),
                "fusion_cls_logits": empty_tensor(0, self.num_dataset_classes),
                "fusion_conf_logits": empty_tensor(0, 1),
                "fusion_box_deltas": empty_tensor(0, 4),
                "objectness_logits": empty_tensor(0, 1),
                "class_conf_logits": empty_tensor(0, 1),
                "consistency_logits": empty_tensor(0, 1),
                "cls_fusion_weights": empty_tensor(0, 3),
                "conf_fusion_weights": empty_tensor(0, 3),
                "box_gate": empty_tensor(0, 1),
                "glip_accept_logits": empty_tensor(0, 1),
                "raw_glip_accept_probs": empty_tensor(0, 1),
                "glip_accept_probs": empty_tensor(0, 1),
                "glip_rank_logits": empty_tensor(0, 1),
                "iou_quality_logits": empty_tensor(0, 1),
                "quality_logits": empty_tensor(0, 1),
                "pre_accept_conf_logits": empty_tensor(0, 1),
                "cascade_boxes": empty_tensor(0, 2, 4),
                "reliability_features": empty_tensor(0, 17),
            }

        if direct_all:
            glip_mask = proposal_source.eq(1)
            glip_sem = self.null_glip_semantic.view(1, -1).expand(num_obj, -1).clone()
            glip_query = self.null_glip_query.view(1, -1).expand(num_obj, -1).clone()
            glip_conf_box = self.null_glip_conf_box.view(1, -1).expand(num_obj, -1).clone()
            glip_sem[glip_mask] = glip_semantic_tokens
            glip_query[glip_mask] = glip_query_tokens
            glip_conf_box[glip_mask] = self.conf_box_proj(torch.cat([glip_boxes, glip_scores.unsqueeze(-1)], dim=-1))
        else:
            glip_sem, glip_query, glip_conf_box = self._gather_glip_tokens(
                glip_semantic_tokens, glip_query_tokens, glip_boxes, glip_scores,
                matched_glip_indices, valid_mask,
            )
        reliability_features = self._build_reliability_features(
            yolo_boxes=yolo_boxes,
            yolo_scores=yolo_scores,
            yolo_class_probs=yolo_class_probs,
            yolo_class_ids=yolo_class_ids,
            glip_boxes=glip_boxes,
            glip_scores=glip_scores,
            glip_class_probs=glip_class_probs,
            matched_glip_indices=matched_glip_indices,
            valid_mask=valid_mask,
            match_scores=match_scores,
            yolo_prior_tokens=yolo_prior_tokens,
            yolo_roi_tokens=yolo_roi_tokens,
            glip_semantic_tokens=glip_sem,
            glip_query_tokens=glip_query,
            proposal_source=proposal_source,
            device=yolo_prior_tokens.device,
            dtype=yolo_prior_tokens.dtype,
        )
        reliability_token = self.reliability_proj(reliability_features)
        source_ids = (
            proposal_source.clamp(0, 1).long()
            if proposal_source is not None
            else torch.zeros(num_obj, dtype=torch.long, device=yolo_prior_tokens.device)
        )
        source_token = self.source_embedding(source_ids)

        fused_tokens = self._mix_candidate_tokens(
            yolo_prior_tokens, yolo_roi_tokens, reliability_token,
            glip_sem, glip_query, glip_conf_box, valid_mask,
            source_token, proposal_batch_indices,
        )
        conditioned_tokens = fused_tokens + source_token

        shared_cls_logits = self.cls_head(conditioned_tokens)
        shared_conf_logits = self.conf_head(conditioned_tokens)
        shared_box_deltas = self.box_head(conditioned_tokens)
        yolo_branch_cls_logits = self.yolo_cls_head(conditioned_tokens)
        yolo_branch_conf_logits = self.yolo_conf_head(conditioned_tokens)
        yolo_branch_box_deltas = self.yolo_box_head(conditioned_tokens)
        glip_branch_cls_logits = self.glip_cls_head(conditioned_tokens)
        glip_branch_conf_logits = self.glip_conf_head(conditioned_tokens)
        glip_branch_box_deltas = self.glip_box_head(conditioned_tokens)
        is_glip_only = source_ids.eq(1).unsqueeze(-1)
        fusion_cls_logits = torch.where(is_glip_only, glip_branch_cls_logits, yolo_branch_cls_logits)
        fusion_conf_logits = torch.where(is_glip_only, glip_branch_conf_logits, yolo_branch_conf_logits)
        raw_box_deltas = torch.where(is_glip_only, glip_branch_box_deltas, yolo_branch_box_deltas)
        fusion_cls_logits = 0.5 * (fusion_cls_logits + shared_cls_logits)
        fusion_conf_logits = 0.5 * (fusion_conf_logits + shared_conf_logits)
        raw_box_deltas = 0.5 * (raw_box_deltas + shared_box_deltas)
        box_deltas = torch.tanh(raw_box_deltas) * self.max_box_delta
        box_gate = self.box_gate_head(conditioned_tokens).sigmoid()
        if self.disable_box_refinement:


            box_deltas = torch.zeros_like(box_deltas)
            box_gate = torch.zeros_like(box_gate)
            boxes = yolo_boxes
            cascade_boxes = boxes.unsqueeze(1).expand(-1, len(self.cascade_box_heads), -1)
        else:
            boxes = self._conservative_boxes(yolo_boxes, box_deltas, box_gate)
            cascade_boxes_list = []
            for stage_idx, refine_head in enumerate(self.cascade_box_heads):
                box_geom = self._box_geometry_features(boxes)
                stage_delta = refine_head(torch.cat([conditioned_tokens, box_geom], dim=-1))
                if self.identity_preserving:
                    stage_delta = stage_delta * self.cascade_gate_logits[stage_idx].sigmoid()
                boxes = self._refine_boxes_xyxy(
                    boxes,
                    stage_delta,
                    scale=self.cascade_box_scales[min(stage_idx, len(self.cascade_box_scales) - 1)],
                )
                cascade_boxes_list.append(boxes)
            cascade_boxes = (
                torch.stack(cascade_boxes_list, dim=1)
                if cascade_boxes_list
                else boxes.unsqueeze(1)
            )

        yolo_cls_logits = self._yolo_class_logits(
            num_obj=num_obj,
            class_probs=yolo_class_probs,
            class_ids=yolo_class_ids,
            ref=yolo_prior_tokens,
        )
        if direct_all:
            matched_glip_cls_logits = yolo_prior_tokens.new_zeros(num_obj, self.num_dataset_classes)
            if glip_class_logits is not None:
                matched_glip_cls_logits[proposal_source.eq(1)] = glip_class_logits
        else:
            matched_glip_cls_logits = self._gather_matched_class_logits(
                glip_class_logits, matched_glip_indices, valid_mask, ref=yolo_prior_tokens,
            )
        cls_gate_logits = self.cls_gate_head(conditioned_tokens)
        conf_gate_logits = self.conf_gate_head(conditioned_tokens)
        cls_weights = self._masked_gate_weights(cls_gate_logits, valid_mask)
        conf_weights = self._masked_gate_weights(conf_gate_logits, valid_mask)
        cls_logits = (
            cls_weights[:, 0:1] * yolo_cls_logits
            + cls_weights[:, 1:2] * matched_glip_cls_logits
            + cls_weights[:, 2:3] * fusion_cls_logits
        )
        pre_identity_cls_logits = cls_logits
        if self.identity_preserving:
            cls_scale = self.cls_residual_logit.sigmoid()
            cls_logits = yolo_cls_logits + cls_scale * (
                pre_identity_cls_logits - yolo_cls_logits
            )

        yolo_conf_logits = self._score_logits(yolo_scores, num_obj, yolo_prior_tokens).unsqueeze(-1)
        if direct_all:
            glip_conf_logits = yolo_prior_tokens.new_zeros(num_obj)
            glip_conf_logits[proposal_source.eq(1)] = glip_scores.clamp(1e-6, 1.0 - 1e-6).logit()
            glip_conf_logits = glip_conf_logits.unsqueeze(-1)
        else:
            glip_conf_logits = self._gather_matched_score_logits(
                glip_scores, matched_glip_indices, valid_mask, ref=yolo_prior_tokens,
            ).unsqueeze(-1)
        ensemble_conf_logits = (
            conf_weights[:, 0:1] * yolo_conf_logits
            + conf_weights[:, 1:2] * glip_conf_logits
            + conf_weights[:, 2:3] * fusion_conf_logits
        )
        objectness_logits = self.objectness_head(conditioned_tokens)
        class_conf_logits = self.class_conf_head(conditioned_tokens)
        consistency_logits = self.consistency_head(conditioned_tokens)
        decomposed_conf_logits = objectness_logits + class_conf_logits + consistency_logits
        pre_accept_conf_logits = 0.5 * ensemble_conf_logits + 0.5 * decomposed_conf_logits
        pre_identity_conf_logits = pre_accept_conf_logits
        if self.identity_preserving:
            conf_scale = self.conf_residual_logit.sigmoid()
            pre_accept_conf_logits = yolo_conf_logits + conf_scale * (
                pre_identity_conf_logits - yolo_conf_logits
            )

        glip_accept_logits = self.glip_accept_head(conditioned_tokens)
        raw_glip_accept_probs = glip_accept_logits.sigmoid()
        glip_accept_probs = (
            raw_glip_accept_probs if self.glip_acceptance_cap is None
            else raw_glip_accept_probs * self.glip_acceptance_cap
        )
        glip_rank_logits = self.glip_rank_head(conditioned_tokens)
        iou_quality_logits = self.iou_quality_head(conditioned_tokens)
        if self.enable_glip_acceptance:
            conf_probs = pre_accept_conf_logits.sigmoid()
            final_conf_probs = torch.where(is_glip_only, conf_probs * glip_accept_probs, conf_probs)
            conf_logits = final_conf_probs.clamp(1e-6, 1.0 - 1e-6).logit()
        else:



            conf_logits = pre_accept_conf_logits
        pre_quality_conf_logits = conf_logits
        quality_probs = iou_quality_logits.sigmoid()
        conf_probs = conf_logits.sigmoid()
        quality_aware_conf = (conf_probs * quality_probs.sqrt()).clamp(1e-6, 1.0 - 1e-6)
        conf_logits = quality_aware_conf.logit()
        if self.identity_preserving:
            quality_scale = self.quality_residual_logit.sigmoid()
            conf_logits = pre_quality_conf_logits + quality_scale * (iou_quality_logits - 1.0)
        return {
            "fused_tokens": fused_tokens,
            "cls_logits": cls_logits,
            "boxes": boxes,
            "cascade_boxes": cascade_boxes,
            "box_deltas": box_deltas,
            "conf_logits": conf_logits,
            "quality_logits": iou_quality_logits,
            "iou_quality_logits": iou_quality_logits,
            "pre_accept_conf_logits": pre_accept_conf_logits,
            "objectness_logits": objectness_logits,
            "class_conf_logits": class_conf_logits,
            "consistency_logits": consistency_logits,
            "fusion_cls_logits": fusion_cls_logits,
            "fusion_conf_logits": fusion_conf_logits,
            "fusion_box_deltas": raw_box_deltas,
            "cls_fusion_weights": cls_weights,
            "conf_fusion_weights": conf_weights,
            "box_gate": box_gate,
            "glip_accept_logits": glip_accept_logits,
            "raw_glip_accept_probs": raw_glip_accept_probs,
            "glip_accept_probs": glip_accept_probs,
            "glip_rank_logits": glip_rank_logits,
            "yolo_cls_logits": yolo_cls_logits,
            "matched_glip_cls_logits": matched_glip_cls_logits,
            "yolo_conf_logits": yolo_conf_logits,
            "matched_glip_conf_logits": glip_conf_logits,
            "reliability_features": reliability_features,
            "pre_identity_cls_logits": pre_identity_cls_logits,
            "pre_identity_conf_logits": pre_identity_conf_logits,
            "source_identity_cls_scale": self.cls_residual_logit.sigmoid(),
            "source_identity_conf_scale": self.conf_residual_logit.sigmoid(),
            "source_identity_quality_scale": self.quality_residual_logit.sigmoid(),
            "cascade_gate_probs": self.cascade_gate_logits.sigmoid(),
        }

    def _mean_detector_context(
        self,
        tokens: Tensor,
        proposal_batch_indices: Optional[Tensor],
        source_ids: Tensor,
        source: int,
    ) -> Tensor:
        if proposal_batch_indices is None:
            proposal_batch_indices = torch.zeros(
                tokens.size(0), dtype=torch.long, device=tokens.device
            )
        if proposal_batch_indices.ndim != 1 or proposal_batch_indices.size(0) != tokens.size(0):
            raise ValueError("proposal_batch_indices must be [N]")
        proposal_batch_indices = proposal_batch_indices.to(device=tokens.device, dtype=torch.long)
        num_images = int(proposal_batch_indices.max().item()) + 1
        sums = tokens.new_zeros(num_images, tokens.size(1))
        counts = tokens.new_zeros(num_images, 1)
        mask = source_ids.eq(source)
        if bool(mask.any()):
            batch_indices = proposal_batch_indices[mask]
            sums.index_add_(0, batch_indices, tokens[mask])
            counts.index_add_(0, batch_indices, tokens.new_ones((int(mask.sum().item()), 1)))
        means = sums / counts.clamp_min(1.0)
        return means[proposal_batch_indices]

    def _init_conservative_gates(self) -> None:

        gate_bias = torch.tensor([0.6, 0.3, 0.1]).log()
        nn.init.zeros_(self.cls_gate_head.weight)
        nn.init.zeros_(self.conf_gate_head.weight)
        with torch.no_grad():
            self.cls_gate_head.bias.copy_(gate_bias)
            self.conf_gate_head.bias.copy_(gate_bias)
            self.box_gate_head.bias.fill_(-4.0)
            self.glip_accept_head.bias.fill_(-2.2)
            if self.identity_preserving and self.enable_glip_acceptance:
                acceptance_probability = 0.1
                if self.glip_acceptance_cap is not None:
                    acceptance_probability /= self.glip_acceptance_cap
                if not 0.0 < acceptance_probability < 1.0:
                    raise ValueError("Acceptance cap cannot represent initial probability 0.1")
                self.glip_accept_head.bias.fill_(
                    torch.logit(torch.tensor(acceptance_probability)).item()
                )
        nn.init.zeros_(self.box_gate_head.weight)
        nn.init.zeros_(self.glip_accept_head.weight)
        nn.init.zeros_(self.glip_rank_head.weight)
        nn.init.zeros_(self.iou_quality_head.weight)
        nn.init.zeros_(self.objectness_head.weight)
        nn.init.zeros_(self.class_conf_head.weight)
        nn.init.zeros_(self.consistency_head.weight)
        with torch.no_grad():
            self.glip_rank_head.bias.zero_()
            self.iou_quality_head.bias.fill_(1.0)
            self.objectness_head.bias.zero_()
            self.class_conf_head.bias.zero_()
            self.consistency_head.bias.zero_()

    def _apply_detection_memory(
        self,
        fused_tokens: Tensor,
        proposal_batch_indices: Optional[Tensor],
    ) -> Tensor:

        if self.memory_tokens <= 0 or fused_tokens.size(0) == 0:
            return fused_tokens
        if proposal_batch_indices is None:
            proposal_batch_indices = torch.zeros(
                fused_tokens.size(0),
                dtype=torch.long,
                device=fused_tokens.device,
            )
        out = fused_tokens.clone()
        for batch_id in proposal_batch_indices.unique(sorted=True):
            obj_mask = proposal_batch_indices == batch_id
            obj_indices = obj_mask.nonzero(as_tuple=False).flatten()
            if obj_indices.numel() == 0:
                continue
            memory = self.image_memory_tokens.unsqueeze(0).expand(1, -1, -1)
            objects = fused_tokens[obj_indices].unsqueeze(0)
            encoded = self.memory_encoder(torch.cat([memory, objects], dim=1))
            out[obj_indices] = encoded[:, self.memory_tokens :, :].squeeze(0)
        return out

    def _conservative_boxes(
        self,
        yolo_boxes: Optional[Tensor],
        box_deltas: Tensor,
        box_gate: Tensor,
    ) -> Tensor:
        if yolo_boxes is None:
            return box_deltas.clamp(0.0, 1.0)
        return (yolo_boxes + box_gate * box_deltas).clamp(0.0, 1.0)

    def _box_geometry_features(self, boxes: Tensor) -> Tensor:
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        w = (x2 - x1).clamp_min(1e-6)
        h = (y2 - y1).clamp_min(1e-6)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        return torch.stack([cx, cy, w.log().clamp(-8.0, 0.0), h.log().clamp(-8.0, 0.0)], dim=-1)

    def _refine_boxes_xyxy(self, boxes: Tensor, raw_delta: Tensor, scale: float) -> Tensor:
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        w = (x2 - x1).clamp_min(1e-6)
        h = (y2 - y1).clamp_min(1e-6)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        dx, dy, dw, dh = torch.tanh(raw_delta).unbind(dim=-1)
        refined_cx = cx + dx * w * scale
        refined_cy = cy + dy * h * scale
        refined_w = (w * torch.exp(dw * scale)).clamp(1e-5, 1.0)
        refined_h = (h * torch.exp(dh * scale)).clamp(1e-5, 1.0)
        refined = torch.stack(
            [
                refined_cx - 0.5 * refined_w,
                refined_cy - 0.5 * refined_h,
                refined_cx + 0.5 * refined_w,
                refined_cy + 0.5 * refined_h,
            ],
            dim=-1,
        )
        refined = refined.clamp(0.0, 1.0)
        rx1, ry1, rx2, ry2 = refined.unbind(dim=-1)
        rx2 = torch.maximum(rx2, rx1 + 1e-5).clamp(max=1.0)
        ry2 = torch.maximum(ry2, ry1 + 1e-5).clamp(max=1.0)
        return torch.stack([rx1, ry1, rx2, ry2], dim=-1)

    def _masked_gate_weights(self, gate_logits: Tensor, valid_mask: Tensor) -> Tensor:

        masked = gate_logits.clone()
        masked[:, 1] = torch.where(valid_mask, masked[:, 1], masked[:, 1].new_full((), -20.0))
        return masked.softmax(dim=-1)

    def _yolo_class_logits(
        self,
        num_obj: int,
        class_probs: Optional[Tensor],
        class_ids: Optional[Tensor],
        ref: Tensor,
    ) -> Tensor:
        if class_probs is not None:
            return class_probs.clamp_min(1e-6).log()
        if class_ids is not None:
            ids = class_ids.long().clamp(0, self.num_dataset_classes - 1)
            probs = F.one_hot(ids, num_classes=self.num_dataset_classes).to(ref.dtype)
            probs = probs * 0.99 + (1.0 - probs) * (0.01 / max(self.num_dataset_classes - 1, 1))
            return probs.clamp_min(1e-6).log()
        return ref.new_zeros(num_obj, self.num_dataset_classes)

    def _gather_matched_class_logits(
        self,
        glip_class_logits: Optional[Tensor],
        matched_glip_indices: Optional[Tensor],
        valid_mask: Tensor,
        ref: Tensor,
    ) -> Tensor:
        num_obj = matched_glip_indices.size(0)
        if glip_class_logits is None or glip_class_logits.size(0) == 0:
            return ref.new_zeros(num_obj, self.num_dataset_classes)
        gathered = glip_class_logits[matched_glip_indices.clamp_min(0)]
        return torch.where(valid_mask.unsqueeze(-1), gathered, torch.zeros_like(gathered))

    def _score_logits(self, scores: Optional[Tensor], num_obj: int, ref: Tensor) -> Tensor:
        if scores is None:
            return ref.new_zeros(num_obj)
        return scores.clamp(1e-6, 1.0 - 1e-6).logit()

    def _gather_matched_score_logits(
        self,
        glip_scores: Tensor,
        matched_glip_indices: Tensor,
        valid_mask: Tensor,
        ref: Tensor,
    ) -> Tensor:
        num_obj = matched_glip_indices.size(0)
        if glip_scores.size(0) == 0:
            return ref.new_zeros(num_obj)
        gathered = glip_scores[matched_glip_indices.clamp_min(0)].clamp(1e-6, 1.0 - 1e-6).logit()
        return torch.where(valid_mask, gathered, torch.zeros_like(gathered))

    def _build_reliability_features(
        self,
        yolo_boxes: Optional[Tensor],
        yolo_scores: Optional[Tensor],
        yolo_class_probs: Optional[Tensor],
        yolo_class_ids: Optional[Tensor],
        glip_boxes: Tensor,
        glip_scores: Tensor,
        glip_class_probs: Optional[Tensor],
        matched_glip_indices: Optional[Tensor],
        valid_mask: Tensor,
        match_scores: Optional[Tensor],
        yolo_prior_tokens: Tensor,
        yolo_roi_tokens: Tensor,
        glip_semantic_tokens: Tensor,
        glip_query_tokens: Tensor,
        proposal_source: Optional[Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        num_obj = yolo_prior_tokens.size(0)
        zeros = torch.zeros(num_obj, device=device, dtype=dtype)
        if self.proposal_mode == "direct_all":


            yolo_score = yolo_scores.to(device=device, dtype=dtype) if yolo_scores is not None else zeros
            source_flag = proposal_source.to(device=device, dtype=dtype) if proposal_source is not None else zeros
            glip_score = zeros
            if glip_scores.numel() > 0 and proposal_source is not None:
                glip_score[proposal_source.eq(1)] = glip_scores.to(device=device, dtype=dtype)
            return torch.stack(
                [zeros, zeros, zeros, zeros, zeros, zeros, zeros,
                 yolo_score, glip_score, zeros, zeros, zeros, zeros,
                 zeros, zeros, zeros, source_flag], dim=-1
            )
        if matched_glip_indices is None:
            raise ValueError("matched_union reliability features require matched_glip_indices")
        if yolo_boxes is None or glip_boxes.size(0) == 0:
            yolo_score = yolo_scores.to(device=device, dtype=dtype) if yolo_scores is not None else zeros
            match_score = match_scores.to(device=device, dtype=dtype) if match_scores is not None else zeros
            return torch.stack(
                [
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    yolo_score,
                    zeros,
                    zeros,
                    match_score,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                ],
                dim=-1,
            )

        safe_idx = matched_glip_indices.clamp_min(0)
        yb = yolo_boxes.to(device=device, dtype=dtype)
        gb = glip_boxes[safe_idx].to(device=device, dtype=dtype)
        yx1, yy1, yx2, yy2 = yb.unbind(dim=-1)
        gx1, gy1, gx2, gy2 = gb.unbind(dim=-1)
        yw = (yx2 - yx1).clamp_min(1e-6)
        yh = (yy2 - yy1).clamp_min(1e-6)
        gw = (gx2 - gx1).clamp_min(1e-6)
        gh = (gy2 - gy1).clamp_min(1e-6)
        inter_w = (torch.minimum(yx2, gx2) - torch.maximum(yx1, gx1)).clamp_min(0.0)
        inter_h = (torch.minimum(yy2, gy2) - torch.maximum(yy1, gy1)).clamp_min(0.0)
        inter = inter_w * inter_h
        y_area = yw * yh
        g_area = gw * gh
        iou = inter / (y_area + g_area - inter).clamp_min(1e-6)
        yc = torch.stack([yx1 + 0.5 * yw, yy1 + 0.5 * yh], dim=-1)
        gc = torch.stack([gx1 + 0.5 * gw, gy1 + 0.5 * gh], dim=-1)
        center_dist = (yc - gc).norm(dim=-1)
        w_ratio = (yw / gw).log().clamp(-4.0, 4.0)
        h_ratio = (yh / gh).log().clamp(-4.0, 4.0)
        area_ratio = (y_area / g_area).log().clamp(-4.0, 4.0)
        class_sim = self._matched_class_similarity(
            yolo_class_probs=yolo_class_probs,
            yolo_class_ids=yolo_class_ids,
            glip_class_probs=glip_class_probs,
            matched_glip_indices=matched_glip_indices,
            valid_mask=valid_mask,
            ref=zeros,
        )
        yolo_score = yolo_scores.to(device=device, dtype=dtype) if yolo_scores is not None else zeros
        glip_score = glip_scores[safe_idx].to(device=device, dtype=dtype)
        score_gap = (yolo_score - glip_score).abs()
        match_score = match_scores.to(device=device, dtype=dtype) if match_scores is not None else zeros
        class_agree = self._matched_class_top1_agreement(
            yolo_class_probs=yolo_class_probs,
            yolo_class_ids=yolo_class_ids,
            glip_class_probs=glip_class_probs,
            matched_glip_indices=matched_glip_indices,
            valid_mask=valid_mask,
            ref=zeros,
        )
        glip_margin = self._matched_class_margin(
            glip_class_probs=glip_class_probs,
            matched_glip_indices=matched_glip_indices,
            valid_mask=valid_mask,
            ref=zeros,
        )
        roi_sem_sim = F.cosine_similarity(yolo_roi_tokens.to(dtype), glip_semantic_tokens.to(dtype), dim=-1)
        roi_query_sim = F.cosine_similarity(yolo_roi_tokens.to(dtype), glip_query_tokens.to(dtype), dim=-1)
        prior_sem_sim = F.cosine_similarity(yolo_prior_tokens.to(dtype), glip_semantic_tokens.to(dtype), dim=-1)
        source_flag = proposal_source.to(device=device, dtype=dtype) if proposal_source is not None else zeros
        score_dir = yolo_score - glip_score
        valid = valid_mask.to(device=device).to(dtype)
        features = torch.stack(
            [
                iou,
                center_dist,
                w_ratio,
                h_ratio,
                area_ratio,
                class_sim,
                class_agree,
                yolo_score,
                glip_score,
                score_gap,
                match_score,
                score_dir,
                glip_margin,
                roi_sem_sim,
                roi_query_sim,
                prior_sem_sim,
                source_flag,
            ],
            dim=-1,
        )
        return features * valid.unsqueeze(-1)

    def _matched_class_similarity(
        self,
        yolo_class_probs: Optional[Tensor],
        yolo_class_ids: Optional[Tensor],
        glip_class_probs: Optional[Tensor],
        matched_glip_indices: Tensor,
        valid_mask: Tensor,
        ref: Tensor,
    ) -> Tensor:
        if glip_class_probs is None or glip_class_probs.size(0) == 0:
            return ref
        glip_probs = glip_class_probs[matched_glip_indices.clamp_min(0)]
        if yolo_class_probs is not None:
            sim = (yolo_class_probs.to(glip_probs.dtype) * glip_probs).sum(dim=-1)
        elif yolo_class_ids is not None:
            ids = yolo_class_ids.long().clamp(0, glip_probs.size(-1) - 1)
            sim = glip_probs.gather(1, ids.unsqueeze(-1)).squeeze(-1)
        else:
            sim = ref
        return torch.where(valid_mask, sim.to(ref.dtype), ref)

    def _matched_class_top1_agreement(
        self,
        yolo_class_probs: Optional[Tensor],
        yolo_class_ids: Optional[Tensor],
        glip_class_probs: Optional[Tensor],
        matched_glip_indices: Tensor,
        valid_mask: Tensor,
        ref: Tensor,
    ) -> Tensor:
        if glip_class_probs is None or glip_class_probs.size(0) == 0:
            return ref
        glip_top1 = glip_class_probs[matched_glip_indices.clamp_min(0)].argmax(dim=-1)
        if yolo_class_probs is not None:
            yolo_top1 = yolo_class_probs.argmax(dim=-1)
        elif yolo_class_ids is not None:
            yolo_top1 = yolo_class_ids.long()
        else:
            return ref
        agree = yolo_top1.eq(glip_top1).to(ref.dtype)
        return torch.where(valid_mask, agree, ref)

    def _matched_class_margin(
        self,
        glip_class_probs: Optional[Tensor],
        matched_glip_indices: Tensor,
        valid_mask: Tensor,
        ref: Tensor,
    ) -> Tensor:
        if glip_class_probs is None or glip_class_probs.size(0) == 0:
            return ref
        glip_probs = glip_class_probs[matched_glip_indices.clamp_min(0)]
        top2 = torch.topk(glip_probs, k=min(2, glip_probs.size(-1)), dim=-1).values
        margin = top2[:, 0] if top2.size(-1) == 1 else top2[:, 0] - top2[:, 1]
        return torch.where(valid_mask, margin.to(ref.dtype), ref)

    def _gather_glip_tokens(
        self,
        glip_semantic_tokens: Tensor,
        glip_query_tokens: Tensor,
        glip_boxes: Tensor,
        glip_scores: Tensor,
        matched_glip_indices: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        num_obj = matched_glip_indices.size(0)
        safe_idx = matched_glip_indices.clamp_min(0)

        if glip_semantic_tokens.size(0) == 0:
            glip_sem = self.null_glip_semantic.view(1, -1).expand(num_obj, -1)
            glip_query = self.null_glip_query.view(1, -1).expand(num_obj, -1)
            glip_conf_box = self.null_glip_conf_box.view(1, -1).expand(num_obj, -1)
            return glip_sem, glip_query, glip_conf_box

        glip_sem = glip_semantic_tokens[safe_idx]
        glip_query = glip_query_tokens[safe_idx]
        conf_box = torch.cat([glip_boxes[safe_idx], glip_scores[safe_idx].unsqueeze(-1)], dim=-1)
        glip_conf_box = self.conf_box_proj(conf_box)

        mask = valid_mask.unsqueeze(-1)
        glip_sem = torch.where(mask, glip_sem, self.null_glip_semantic.view(1, -1))
        glip_query = torch.where(mask, glip_query, self.null_glip_query.view(1, -1))
        glip_conf_box = torch.where(mask, glip_conf_box, self.null_glip_conf_box.view(1, -1))
        return glip_sem, glip_query, glip_conf_box
