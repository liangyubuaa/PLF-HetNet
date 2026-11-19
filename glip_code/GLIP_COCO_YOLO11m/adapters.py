
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torchvision.ops import nms

from .calibrator import DetectionScoreCalibrator, build_detection_calibration_features


def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_xywh_to_xyxy(boxes: Tensor) -> Tensor:
    x, y, w, h = boxes.unbind(dim=-1)
    return torch.stack([x - 0.5 * w, y - 0.5 * h, x + 0.5 * w, y + 0.5 * h], dim=-1)


@contextmanager
def _temporary_eval(module: nn.Module, enabled: bool):
    was_training = module.training
    if enabled:
        module.eval()
    try:
        yield
    finally:
        if enabled and was_training:
            module.train()


@contextmanager
def _inference_no_grad(module: nn.Module):
    requires_grad = any(parameter.requires_grad for parameter in module.parameters())
    with (torch.enable_grad() if requires_grad else torch.no_grad()):
        yield


class YOLO11IntermediateAdapter(nn.Module):

    def __init__(
        self,
        yolo_model: nn.Module,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 300,
        feature_levels: int = 2,
        force_eval: bool = True,
        detach_outputs: bool = True,
        score_calibrator: Optional[DetectionScoreCalibrator] = None,
        calibrator_alpha: float = 1.0,
        calibrator_beta: float = 1.0,
        calibrator_score_floor: float = 0.05,
    ) -> None:
        super().__init__()
        self.yolo_model = yolo_model
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.feature_levels = feature_levels
        self.force_eval = force_eval
        self.detach_outputs = detach_outputs
        self.score_calibrator = score_calibrator
        self.calibrator_alpha = calibrator_alpha
        self.calibrator_beta = calibrator_beta
        self.calibrator_score_floor = calibrator_score_floor

    def forward(self, images: Tensor) -> Dict[str, Tensor | List[Tensor] | Tuple[int, int]]:
        if images.ndim != 4:
            raise ValueError(f"images must be [B, C, H, W], got {tuple(images.shape)}")
        with _temporary_eval(self.yolo_model, self.force_eval):
            pred, feature_maps = self._forward_with_feature_maps(images)

        decoded = self._extract_decoded_predictions(pred)
        yolo = self._postprocess_predictions(decoded, image_size=images.shape[-2:])
        if self.detach_outputs:
            yolo = {
                key: value.detach() if isinstance(value, Tensor) else value
                for key, value in yolo.items()
            }
            feature_maps = [f.detach() for f in feature_maps]
        yolo["yolo_feature_maps"] = feature_maps
        yolo["image_size"] = tuple(images.shape[-2:])
        return yolo

    def _forward_with_feature_maps(self, images: Tensor) -> tuple[object, List[Tensor]]:
        model_layers = getattr(self.yolo_model, "model", None)
        save = getattr(self.yolo_model, "save", [])
        if model_layers is None:
            raise ValueError(
                "Cannot extract YOLO11 feature maps from this model. Pass the "
                "underlying Ultralytics PyTorch model, e.g. YOLO(weights).model."
            )

        x: object = images
        saved: list[object] = []
        detect_inputs: Optional[Sequence[Tensor]] = None
        for layer_index, module in enumerate(model_layers):
            from_idx = getattr(module, "f", -1)
            if from_idx != -1:
                x = saved[from_idx] if isinstance(from_idx, int) else [
                    x if j == -1 else saved[j] for j in from_idx
                ]
            is_last = layer_index == len(model_layers) - 1
            if is_last and isinstance(x, (list, tuple)) and all(isinstance(t, Tensor) for t in x):
                detect_inputs = list(x)
            x = module(x)
            module_index = getattr(module, "i", layer_index)
            saved.append(x if module_index in save else None)

        if detect_inputs is None or len(detect_inputs) < self.feature_levels:
            raise ValueError("Could not capture YOLO11 detect-head input feature maps")
        return x, list(detect_inputs[-self.feature_levels :])

    def _extract_decoded_predictions(self, pred: object) -> Tensor:

        if isinstance(pred, tuple):
            pred = pred[0]
        if isinstance(pred, dict):
            raise ValueError("YOLO11 model returned training-style dict; ensure the model is in eval mode")
        if not isinstance(pred, Tensor):
            raise ValueError(f"unexpected YOLO11 output type: {type(pred)!r}")
        if pred.ndim != 3 or pred.size(1) < 5:
            raise ValueError(f"YOLO11 output must be [B, 4 + C, A], got {tuple(pred.shape)}")
        return pred.transpose(1, 2).contiguous()

    def _postprocess_predictions(self, pred: Tensor, image_size: Tuple[int, int]) -> Dict[str, Tensor]:
        image_h, image_w = image_size
        batch_boxes: list[Tensor] = []
        batch_scores: list[Tensor] = []
        batch_raw_scores: list[Tensor] = []
        batch_tp_scores: list[Tensor] = []
        batch_class_ids: list[Tensor] = []
        batch_class_probs: list[Tensor] = []
        batch_indices: list[Tensor] = []
        num_classes = pred.size(-1) - 4

        for b in range(pred.size(0)):
            p = pred[b]
            boxes_xyxy = box_xywh_to_xyxy(p[:, :4])
            class_scores = p[:, 4:].clamp(0.0, 1.0)
            scores, cls_ids = class_scores.max(dim=-1)
            keep = scores >= self.conf_threshold
            if not keep.any():
                continue

            boxes = boxes_xyxy[keep]
            scores_kept = scores[keep]
            cls_ids_kept = cls_ids[keep]
            cls_probs_kept = class_scores[keep]

            offsets = cls_ids_kept.to(boxes.dtype).unsqueeze(1) * max(image_h, image_w)
            keep_nms = nms(boxes + offsets.repeat(1, 4), scores_kept, self.iou_threshold)
            boxes = boxes[keep_nms]
            raw_scores_kept = scores_kept[keep_nms]
            cls_ids_kept = cls_ids_kept[keep_nms]
            cls_probs_kept = cls_probs_kept[keep_nms]

            tp_scores = raw_scores_kept.new_ones(raw_scores_kept.shape)
            rerank_scores = raw_scores_kept
            if self.score_calibrator is not None and boxes.numel() > 0:
                scale = boxes.new_tensor([image_w, image_h, image_w, image_h])
                boxes_norm = (boxes / scale).clamp(0.0, 1.0)
                cls_probs_norm = cls_probs_kept / cls_probs_kept.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                calib_features = build_detection_calibration_features(
                    boxes=boxes_norm,
                    class_probs=cls_probs_norm,
                    class_ids=cls_ids_kept,
                )
                rerank_scores, tp_scores = self.score_calibrator.rescore(
                    raw_scores=raw_scores_kept,
                    features=calib_features,
                    alpha=self.calibrator_alpha,
                    beta=self.calibrator_beta,
                    score_floor=self.calibrator_score_floor,
                )
            rerank_order = rerank_scores.argsort(descending=True)
            keep_topk = rerank_order[: self.max_det]

            boxes = boxes[keep_topk]
            raw_scores_kept = raw_scores_kept[keep_topk]
            rerank_scores = rerank_scores[keep_topk]
            tp_scores = tp_scores[keep_topk]
            cls_ids_kept = cls_ids_kept[keep_topk]
            cls_probs_kept = cls_probs_kept[keep_topk]
            scale = boxes.new_tensor([image_w, image_h, image_w, image_h])
            boxes = (boxes / scale).clamp(0.0, 1.0)
            cls_probs_norm = cls_probs_kept
            cls_probs_norm = cls_probs_norm / cls_probs_norm.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            batch_boxes.append(boxes)
            batch_scores.append(rerank_scores)
            batch_raw_scores.append(raw_scores_kept)
            batch_tp_scores.append(tp_scores)
            batch_class_ids.append(cls_ids_kept)
            batch_class_probs.append(cls_probs_norm)
            batch_indices.append(torch.full((keep_topk.numel(),), b, dtype=torch.long, device=pred.device))

        if not batch_boxes:
            return {
                "yolo_boxes": pred.new_empty(0, 4),
                "yolo_scores": pred.new_empty(0),
                "yolo_raw_scores": pred.new_empty(0),
                "yolo_tp_scores": pred.new_empty(0),
                "yolo_class_ids": torch.empty(0, dtype=torch.long, device=pred.device),
                "yolo_class_probs": pred.new_empty(0, num_classes),
                "yolo_batch_indices": torch.empty(0, dtype=torch.long, device=pred.device),
            }

        return {
            "yolo_boxes": torch.cat(batch_boxes, dim=0),
            "yolo_scores": torch.cat(batch_scores, dim=0),
            "yolo_raw_scores": torch.cat(batch_raw_scores, dim=0),
            "yolo_tp_scores": torch.cat(batch_tp_scores, dim=0),
            "yolo_class_ids": torch.cat(batch_class_ids, dim=0),
            "yolo_class_probs": torch.cat(batch_class_probs, dim=0),
            "yolo_batch_indices": torch.cat(batch_indices, dim=0),
        }



class GLIPIntermediateAdapter(nn.Module):

    def __init__(
        self,
        glip_model: nn.Module,
        class_names: Sequence[str],
        score_threshold: float = 0.05,
        max_det: int = 300,
        force_eval: bool = True,
        detach_outputs: bool = True,
    ) -> None:
        super().__init__()
        self.glip_model = glip_model
        self.class_names = list(class_names)
        self.score_threshold = score_threshold
        self.max_det = max_det
        self.force_eval = force_eval
        self.detach_outputs = detach_outputs
        self.hidden_dim = 256
        self.token_width = 256
        if not 0 < len(self.class_names) <= self.token_width:
            raise ValueError("GLIP class count must fit the class-logit width")
        self._pooler = None
        required = ("_glip_config", "_glip_tokenizer", "_glip_transform")
        missing = [name for name in required if not hasattr(glip_model, name)]
        if missing:
            raise ValueError(f"GLIP model is missing runtime attributes: {missing}")
        from .large_model import glip_caption_and_spans

        self.caption, spans = glip_caption_and_spans(self.class_names)
        tokenized = glip_model._glip_tokenizer([self.caption], return_tensors="pt")
        positive_map = {}
        for index, (start, end) in enumerate(spans):
            start_token = tokenized.char_to_token(start)
            end_token = tokenized.char_to_token(end - 1)
            if start_token is None:
                start_token = tokenized.char_to_token(start + 1)
            if end_token is None:
                end_token = tokenized.char_to_token(end - 2)
            if start_token is None or end_token is None:
                raise RuntimeError(f"Unable to map GLIP category span: {self.caption[start:end]}")
            positive_map[index + 1] = list(range(start_token, end_token + 1))
        self.positive_map = positive_map

    @staticmethod
    def _tensor_to_pil(image: Tensor) -> "Image.Image":
        from PIL import Image

        if image.ndim != 3 or image.size(0) != 3:
            raise ValueError(f"GLIP image must be [3,H,W], got {tuple(image.shape)}")
        if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("GLIP expects finite, unnormalized RGB tensors in [0,1]")
        array = image.mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(array, mode="RGB")

    def forward(self, images: Tensor | Sequence[Tensor]) -> Dict[str, Tensor]:
        if isinstance(images, Tensor):
            if images.ndim != 4:
                raise ValueError(f"images must be [B,3,H,W], got {tuple(images.shape)}")
            image_list = [images[index] for index in range(images.size(0))]
        else:
            image_list = list(images)
        if not image_list:
            raise ValueError("images must not be empty")
        device = next(self.glip_model.parameters()).device
        config = self.glip_model._glip_config
        from maskrcnn_benchmark.structures.image_list import to_image_list
        from maskrcnn_benchmark.structures.bounding_box import BoxList
        from maskrcnn_benchmark.modeling.poolers import Pooler

        if self._pooler is None:
            self._pooler = Pooler(
                output_size=(1, 1),
                scales=(1.0 / 8, 1.0 / 16, 1.0 / 32, 1.0 / 64, 1.0 / 128),
                sampling_ratio=0,
            ).to(device)

        all_boxes: list[Tensor] = []
        all_scores: list[Tensor] = []
        all_queries: list[Tensor] = []
        all_logits: list[Tensor] = []
        all_batch: list[Tensor] = []
        with _temporary_eval(self.glip_model, self.force_eval):
            for batch_index, image in enumerate(image_list):
                pil_image = self._tensor_to_pil(image.detach().cpu())
                transformed = self.glip_model._glip_transform(pil_image, None)
                tensor = transformed[0] if isinstance(transformed, tuple) else transformed
                image_batch = to_image_list(tensor, config.DATALOADER.SIZE_DIVISIBILITY).to(device)
                captured: dict[str, object] = {}

                def _rpn_hook(_module: nn.Module, _inputs: tuple, output: object) -> None:
                    if isinstance(output, tuple) and len(output) >= 3:
                        captured["fused_features"] = output[2]

                rpn = getattr(self.glip_model, "rpn", None)
                if rpn is None:
                    raise RuntimeError("GLIP model does not expose its RPN feature head")
                handle = rpn.register_forward_hook(_rpn_hook)
                with torch.no_grad():
                    try:
                        prediction = self.glip_model(
                            image_batch,
                            captions=[self.caption],
                            positive_map=self.positive_map,
                        )[0]
                    finally:
                        handle.remove()
                fused_features = captured.get("fused_features")
                if not isinstance(fused_features, (list, tuple)) or not fused_features:
                    raise RuntimeError(
                        "GLIP did not return fused visual features; check MODEL.RPN.RETURN_FUSED_FEATURES"
                    )

                transformed_h, transformed_w = image_batch.image_sizes[0]
                prediction = prediction.resize((transformed_w, transformed_h)).convert("xyxy")
                boxes_px = prediction.bbox.float()
                scores = prediction.get_field("scores").float()
                labels = prediction.get_field("labels").long() - 1
                if ((labels < 0) | (labels >= len(self.class_names))).any():
                    raise ValueError("GLIP returned a label outside the COCO prompt")
                keep = torch.nonzero(scores >= self.score_threshold, as_tuple=False).flatten()
                if keep.numel() > self.max_det:
                    keep = keep[scores[keep].topk(self.max_det).indices]
                if not keep.numel():
                    continue
                boxes_px, scores, labels = boxes_px[keep], scores[keep], labels[keep]
                pool_boxlist = BoxList(
                    boxes_px, (int(transformed_w), int(transformed_h)), mode="xyxy"
                ).to(device)
                with torch.no_grad():
                    queries = self._pooler(
                        [feature.float() for feature in fused_features], [pool_boxlist]
                    ).flatten(1)
                if queries.size(1) != self.hidden_dim:
                    raise ValueError("GLIP fused FPN must produce 256-D RoI features")
                scale = boxes_px.new_tensor([transformed_w, transformed_h, transformed_w, transformed_h])
                boxes = (boxes_px / scale).clamp(0.0, 1.0)
                logits = boxes.new_full((boxes.size(0), self.token_width), -20.0)
                logits.scatter_(1, labels.unsqueeze(1), scores.clamp(1e-5, 1 - 1e-5).logit().unsqueeze(1))
                all_boxes.append(boxes.to(device))
                all_scores.append(scores.to(device))
                all_logits.append(logits.to(device))
                all_queries.append(queries.to(device))
                all_batch.append(torch.full((boxes.size(0),), batch_index, dtype=torch.long, device=device))

        if not all_boxes:
            empty = torch.empty(0, device=device)
            result = {
                "glip_boxes": empty.reshape(0, 4),
                "glip_scores": empty,
                "glip_roi_features": empty.reshape(0, self.hidden_dim),
                "glip_class_logits": empty.reshape(0, self.token_width),
                "glip_batch_indices": torch.empty(0, dtype=torch.long, device=device),
            }
        else:
            result = {
                "glip_boxes": torch.cat(all_boxes),
                "glip_scores": torch.cat(all_scores),
                "glip_roi_features": torch.cat(all_queries),
                "glip_class_logits": torch.cat(all_logits),
                "glip_batch_indices": torch.cat(all_batch),
            }
        if self.detach_outputs:
            result = {key: value.detach() for key, value in result.items()}
        return result

