
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.ops import batched_nms
from ultralytics import YOLO

from .adapters import YOLOv5IntermediateAdapter, YOLOv8IntermediateAdapter
from .category import LAEDINOFeatureAdapter
from .fusion import YOLODetectionPriorEncoder
from .labels import DOTA_CLASSES
from .lae_dino_backend import LAEDINODetector
from .roi_extractor import YOLOFeatureRoIExtractor
from .transformer_fusion import TransformerFusion
from .universal_union import Detections, UnionConfig, build_union


DEFAULT_YOLO_WEIGHTS = Path("<EXPERIMENT_ROOT>/experiments/yolov8s_dota_v2_hbb_full_retry/weights/best.pt")
DEFAULT_LAE_ROOT = Path("<EXPERIMENT_ROOT>/LAE-DINO")
DEFAULT_LAE_SOURCE_ROOT = DEFAULT_LAE_ROOT / "mmdetection_lae"
DEFAULT_LAE_CONFIG = (
    DEFAULT_LAE_SOURCE_ROOT
    / "configs/lae_dino/lae_dino_swin-t_pretrain_LAE-1M_DOTA_infer.py"
)
DEFAULT_LAE_WEIGHTS = (
    DEFAULT_LAE_ROOT / "checkpoints/lae_dino_swint_lae1m-28ca3a15.pth"
)
DEFAULT_BERT_PATH = DEFAULT_LAE_ROOT / "weights/bert-base-uncased"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class LAEDINOUnionTransformer(nn.Module):

    def __init__(
        self,
        yolo_weights: str | Path = DEFAULT_YOLO_WEIGHTS,
        lae_config: str | Path = DEFAULT_LAE_CONFIG,
        lae_weights: str | Path = DEFAULT_LAE_WEIGHTS,
        lae_source_root: str | Path = DEFAULT_LAE_SOURCE_ROOT,
        bert_path: str | Path = DEFAULT_BERT_PATH,
        device: str = "cuda:0",
        image_size: int = 800,
        yolo_image_size: int | None = None,
        yolo_proposal_threshold: float = 0.001,
        yolo_native_threshold: float = 0.25,
        lae_detection_threshold: float = 0.05,
        lae_append_threshold: float = 0.10,
        match_iou_threshold: float = 0.30,
        nms_iou_threshold: float = 0.60,
        append_policy: str = "unmatched_qualified",
        max_det: int = 300,
    ) -> None:
        super().__init__()
        if not 0 <= yolo_proposal_threshold <= yolo_native_threshold <= 1:
            raise ValueError("YOLO proposal/native confidence thresholds are invalid")
        if not 0 <= lae_detection_threshold <= lae_append_threshold <= 1:
            raise ValueError("LAE-DINO detection/append thresholds are invalid")
        self.device = torch.device(device)
        self.image_size = int(image_size)

        self.yolo_image_size = int(yolo_image_size or image_size)
        self.yolo_native_threshold = float(yolo_native_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_det = int(max_det)
        self.num_classes = len(DOTA_CLASSES)

        yolo_weights = Path(yolo_weights).resolve()
        lae_config = Path(lae_config).resolve()
        lae_weights = Path(lae_weights).resolve()
        if not yolo_weights.is_file():
            raise FileNotFoundError(f"YOLO checkpoint missing: {yolo_weights}")
        is_yolov5 = "yolov5" in str(yolo_weights).lower()
        if is_yolov5:
            import sys
            yolov5_root = Path("<EXPERIMENT_ROOT>/yolo-dior-baselines/yolov5")
            if str(yolov5_root) not in sys.path:
                sys.path.insert(0, str(yolov5_root))
            from models.experimental import attempt_load
            yolo = attempt_load(str(yolo_weights), device=self.device, fuse=True)
        else:
            yolo = YOLO(str(yolo_weights)).model
        yolo = yolo.float().to(self.device).eval()
        if int(yolo.model[-1].nc) != self.num_classes:
            raise ValueError(f"YOLO checkpoint must have {self.num_classes} DOTA classes")
        checkpoint_names = tuple(yolo.names[index].lower() for index in range(self.num_classes))
        if checkpoint_names != DOTA_CLASSES:
            raise ValueError(f"YOLO class order differs from DIOR contract: {checkpoint_names}")
        for parameter in yolo.parameters():
            parameter.requires_grad_(False)

        adapter_class = YOLOv5IntermediateAdapter if is_yolov5 else YOLOv8IntermediateAdapter
        self.yolo_adapter = adapter_class(
            yolo,
            conf_threshold=yolo_proposal_threshold,
            iou_threshold=nms_iou_threshold,
            max_det=max_det,
            force_eval=True,
            detach_outputs=True,
        )
        with torch.no_grad():
            probe = torch.zeros(
                1,
                3,
                self.yolo_image_size,
                self.yolo_image_size,
                device=self.device,
            )
            feature_channels = [
                feature.shape[1]
                for feature in self.yolo_adapter(probe)["yolo_feature_maps"]
            ]

        self.lae_dino = LAEDINODetector(
            config=lae_config,
            checkpoint=lae_weights,
            source_root=lae_source_root,
            bert_path=bert_path,
            device=str(self.device),
            score_threshold=lae_detection_threshold,
            max_det=max_det,
        )
        self.lae_adapter = LAEDINOFeatureAdapter(self.num_classes, hidden_dim=256)
        self.prior_encoder = YOLODetectionPriorEncoder(self.num_classes, 256)
        self.roi_extractor = YOLOFeatureRoIExtractor(
            feature_channels,
            hidden_dim=256,
            roi_size=7,
            num_levels=len(feature_channels),
            normalized_boxes=True,
        )
        self.fusion = TransformerFusion(
            hidden_dim=256,
            num_dataset_classes=self.num_classes,
            num_layers=2,
            num_heads=8,
            memory_tokens=2,
            dropout=0.1,
            confidence_mode="legacy",
            box_refinement="cascade",
            fusion_architecture="transformer",
        )
        self.union_config = UnionConfig(
            append_policy=append_policy,
            association="same_class_iou",
            append_threshold=lae_append_threshold,
            match_threshold=match_iou_threshold,
        )
        self.recipe = {
            "backend": "LAE-DINO-SwinT-LAE-1M",
            "proposal_sources": [("YOLOv5s-DOTA" if is_yolov5 else "YOLO-DOTA"), "LAE-DINO"],
            "large_model_role": "independent open-vocabulary detector",
            "lae_token_source": "class distribution plus box/confidence projection",
            "candidate_core": "transformer",
            "memory_core": "transformer",
            "num_classes": self.num_classes,
            "class_names": list(DOTA_CLASSES),
            "image_size": self.image_size,
            "yolo_image_size": self.yolo_image_size,
            "yolo_proposal_threshold": yolo_proposal_threshold,
            "yolo_native_threshold": yolo_native_threshold,
            "lae_detection_threshold": lae_detection_threshold,
            "lae_append_threshold": lae_append_threshold,
            "match_iou_threshold": match_iou_threshold,
            "nms_iou_threshold": nms_iou_threshold,
            "append_policy": append_policy,
            "yolo_weights": str(yolo_weights),
            "yolo_weights_sha256": sha256(yolo_weights),
            "lae_config": str(lae_config),
            "lae_config_sha256": sha256(lae_config),
            "lae_weights": str(lae_weights),
            "lae_weights_sha256": sha256(lae_weights),
        }
        self._initialize_conservatively()
        self.to(self.device)
        self.eval()

    def _initialize_conservatively(self) -> None:
        with torch.no_grad():
            for name in ("box_head", "yolo_box_head", "gd_box_head"):
                module = getattr(self.fusion, name)
                module.weight.zero_()
                module.bias.zero_()
            for module in self.fusion.cascade_box_heads:
                module[-1].weight.zero_()
                module[-1].bias.zero_()
            for name in ("cls_head", "yolo_cls_head", "gd_cls_head"):
                module = getattr(self.fusion, name)
                module.weight.mul_(0.01)
                module.bias.zero_()
            gate_prior = next(self.fusion.parameters()).new_tensor((0.85, 0.10, 0.05)).log()
            for name in ("cls_gate_head", "conf_gate_head"):
                module = getattr(self.fusion, name)
                module.weight.zero_()
                module.bias.copy_(gate_prior)

    def train(self, mode: bool = True):
        super().train(mode)
        self.yolo_adapter.yolo_model.eval()
        self.lae_dino.eval()
        return self

    def _native_stream(self, proposals: dict[str, Tensor]) -> Detections:
        keep = proposals["yolo_raw_scores"] >= self.yolo_native_threshold
        return Detections(
            boxes=proposals["yolo_boxes"][keep],
            scores=proposals["yolo_scores"][keep],
            labels=proposals["yolo_class_ids"][keep],
            probabilities=proposals["yolo_class_probs"][keep],
            batch_indices=proposals["yolo_batch_indices"][keep],
        )

    def forward(
        self,
        images: Tensor,
        ablation: str = "none",
        lae_override: dict[str, Tensor] | None = None,
        yolo_images: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if ablation not in {"none", "zero_lae_dino", "zero_yolo_roi", "zero_semantic"}:
            raise ValueError(f"unknown ablation: {ablation}")
        images = images.to(self.device)
        yolo_images = images if yolo_images is None else yolo_images.to(self.device)
        proposals = self.yolo_adapter(yolo_images)
        if lae_override is None:
            lae = self.lae_dino(images)
        else:
            expected = {
                "boxes",
                "scores",
                "labels",
                "probabilities",
                "class_logits",
                "batch_indices",
            }
            if set(lae_override) != expected:
                raise ValueError(f"invalid LAE-DINO cache fields: {sorted(lae_override)}")
            lae = {key: value.to(self.device) for key, value in lae_override.items()}

        lae_labels, lae_logits, lae_probs, semantic, query = self.lae_adapter(
            lae["boxes"],
            lae["scores"],
            lae["class_logits"],
        )
        if ablation in {"zero_lae_dino", "zero_semantic"}:
            semantic = torch.zeros_like(semantic)
        if ablation == "zero_lae_dino":
            query = torch.zeros_like(query)

        native = self._native_stream(proposals)
        large = Detections(
            boxes=lae["boxes"],
            scores=lae["scores"],
            labels=lae_labels,
            probabilities=lae_probs,
            batch_indices=lae["batch_indices"],
        )
        union = build_union(native, large, len(images), self.union_config)
        prior_tokens = self.prior_encoder(
            union["proposal_boxes"],
            union["proposal_scores"],
            class_probs=union["proposal_class_probs"],
        )


        roi_visual, roi_tokens = self.roi_extractor(
            proposals["yolo_feature_maps"],
            union["proposal_boxes"],
            union["proposal_batch_indices"],
            tuple(yolo_images.shape[-2:]),
        )
        if ablation == "zero_yolo_roi":
            roi_tokens = torch.zeros_like(roi_tokens)
        fused = self.fusion(
            yolo_prior_tokens=prior_tokens,
            yolo_roi_tokens=roi_tokens,
            gd_semantic_tokens=semantic,
            gd_query_tokens=query,
            gd_boxes=lae["boxes"],
            gd_scores=lae["scores"],
            matched_gd_indices=union["large_indices"],
            valid_mask=union["large_feature_valid"],
            yolo_boxes=union["proposal_boxes"],
            yolo_scores=union["proposal_scores"],
            yolo_class_probs=union["proposal_class_probs"],
            yolo_class_ids=union["proposal_class_ids"],
            gd_class_logits=lae_logits,
            gd_class_probs=lae_probs,
            match_scores=union["match_scores"],
            proposal_source=union["proposal_source"],
            proposal_batch_indices=union["proposal_batch_indices"],
        )
        fused.update(union)
        fused.update(
            lae_dino_class_logits=lae_logits,
            lae_dino_class_probs=lae_probs,
            lae_dino_scores=lae["scores"],
            lae_dino_boxes=lae["boxes"],
            lae_dino_labels=lae_labels,
            lae_dino_batch_indices=lae["batch_indices"],
            roi_visual=roi_visual,
            num_yolo_low_threshold_proposals=torch.tensor(
                len(proposals["yolo_boxes"]), device=images.device
            ),
            num_native_proposals=torch.tensor(len(native.boxes), device=images.device),
            num_lae_dino_proposals=torch.tensor(len(lae["boxes"]), device=images.device),
            is_lae_dino_supplement=union["proposal_source"].eq(1),
            native_boxes=native.boxes,
            native_scores=native.scores,
            native_labels=native.labels,
            native_batch_indices=native.batch_indices,
            batch_size=torch.tensor(len(images), device=images.device),


            raw_yolo_boxes=proposals["yolo_boxes"],
            raw_yolo_scores=proposals["yolo_scores"],
            raw_yolo_class_ids=proposals["yolo_class_ids"],
            raw_yolo_class_probs=proposals["yolo_class_probs"],
            raw_yolo_batch_indices=proposals["yolo_batch_indices"],
            roi_input_size=torch.tensor(
                tuple(yolo_images.shape[-2:]), device=images.device
            ),
            yolo_boxes=union["proposal_boxes"],
            yolo_scores=union["proposal_scores"],
            yolo_class_ids=union["proposal_class_ids"],
            yolo_class_probs=union["proposal_class_probs"],
            yolo_batch_indices=union["proposal_batch_indices"],
        )
        return fused

    @torch.no_grad()
    def postprocess(
        self,
        output: dict[str, Tensor],
        score_threshold: float = 0.001,
    ) -> list[Tensor]:
        class_probs = output["cls_logits"].softmax(dim=-1)
        class_scores, labels = class_probs.max(dim=-1)
        scores = class_scores * output["conf_logits"].sigmoid().flatten()
        results = []
        for batch_id in range(int(output["batch_size"].item())):
            select = output["proposal_batch_indices"] == batch_id
            boxes = output["boxes"][select].clamp(0, 1)
            current_scores = scores[select]
            current_labels = labels[select]
            valid = (
                torch.isfinite(boxes).all(dim=1)
                & torch.isfinite(current_scores)
                & (current_scores >= score_threshold)
                & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            )
            boxes = boxes[valid]
            current_scores = current_scores[valid]
            current_labels = current_labels[valid]
            keep = batched_nms(
                boxes,
                current_scores,
                current_labels,
                self.nms_iou_threshold,
            )[: self.max_det]
            results.append(
                torch.cat(
                    (
                        boxes[keep],
                        current_scores[keep, None],
                        current_labels[keep, None].to(boxes.dtype),
                    ),
                    dim=1,
                )
            )
        return results

    @torch.no_grad()
    def baseline_postprocess(self, output: dict[str, Tensor]) -> list[Tensor]:
        results = []
        for batch_id in range(int(output["batch_size"].item())):
            select = output["native_batch_indices"] == batch_id
            results.append(
                torch.cat(
                    (
                        output["native_boxes"][select],
                        output["native_scores"][select, None],
                        output["native_labels"][select, None].to(
                            output["native_boxes"].dtype
                        ),
                    ),
                    dim=1,
                )
            )
        return results

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
