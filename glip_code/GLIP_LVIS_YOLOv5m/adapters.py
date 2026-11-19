from __future__ import annotations
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple
import torch
from torch import Tensor, nn
from torchvision.ops import nms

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


class YOLOv5IntermediateAdapter(nn.Module):

    def __init__(
        self,
        yolo_model: nn.Module,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 300,
        feature_levels: int = 2,
        force_eval: bool = True,
        detach_outputs: bool = True,
    ) -> None:
        super().__init__()
        self.yolo_model = yolo_model
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.feature_levels = feature_levels
        self.force_eval = force_eval
        self.detach_outputs = detach_outputs

    def forward(self, images: Tensor) -> Dict[str, Tensor | List[Tensor] | Tuple[int, int]]:

        if images.ndim != 4:
            raise ValueError(f"images must be [B, C, H, W], got {tuple(images.shape)}")
        with _temporary_eval(self.yolo_model, self.force_eval):
            pred, feature_maps = self._forward_with_feature_maps(images)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        if pred.ndim != 3 or pred.size(-1) < 6:
            raise ValueError("YOLO output must be [B, A, 5 + num_classes]")

        yolo = self._postprocess_predictions(pred, image_size=images.shape[-2:])
        if self.detach_outputs:
            yolo = {
                key: value.detach() if isinstance(value, Tensor) else value
                for key, value in yolo.items()
            }
            feature_maps = [f.detach() for f in feature_maps]
        yolo["yolo_feature_maps"] = feature_maps
        yolo["image_size"] = tuple(images.shape[-2:])
        return yolo

    def _forward_with_feature_maps(self, images: Tensor) -> tuple[Tensor, List[Tensor]]:
        model_layers = getattr(self.yolo_model, "model", None)
        save = getattr(self.yolo_model, "save", [])
        if model_layers is None:
            output = self.yolo_model(images)
            raise ValueError(
                "Cannot extract YOLO feature maps from this model. Pass a YOLOv5 "
                "DetectionModel-like instance with .model/.save, or provide "
                "intermediate tensors directly to YOLOGLIPBaseFusionDetector."
            )

        x = images
        saved: list[Optional[Tensor]] = []
        detect_inputs: Optional[Sequence[Tensor]] = None
        for layer_index, module in enumerate(model_layers):
            from_idx = getattr(module, "f", -1)
            if from_idx != -1:
                x = saved[from_idx] if isinstance(from_idx, int) else [
                    x if j == -1 else saved[j] for j in from_idx
                ]
            is_last = layer_index == len(model_layers) - 1
            if is_last and isinstance(x, (list, tuple)):
                detect_inputs = list(x)
            x = module(x)
            module_index = getattr(module, "i", layer_index)
            saved.append(x if module_index in save else None)

        if detect_inputs is None or len(detect_inputs) < self.feature_levels:
            raise ValueError("Could not capture YOLO detect-head input feature maps")
        return x, list(detect_inputs[-self.feature_levels :])

    def _postprocess_predictions(self, pred: Tensor, image_size: Tuple[int, int]) -> Dict[str, Tensor]:
        image_h, image_w = image_size
        batch_boxes: list[Tensor] = []
        batch_scores: list[Tensor] = []
        batch_class_ids: list[Tensor] = []
        batch_class_probs: list[Tensor] = []
        batch_indices: list[Tensor] = []
        num_classes = pred.size(-1) - 5

        for b in range(pred.size(0)):
            p = pred[b]
            obj = p[:, 4]
            cls_probs = p[:, 5:]
            cls_scores, cls_ids = cls_probs.max(dim=-1)
            scores = obj * cls_scores
            keep = scores >= self.conf_threshold
            if not keep.any():
                continue

            boxes = box_xywh_to_xyxy(p[keep, :4])
            scores_kept = scores[keep]
            cls_ids_kept = cls_ids[keep]
            cls_probs_kept = cls_probs[keep]


            offsets = cls_ids_kept.to(boxes.dtype).unsqueeze(1) * max(image_h, image_w)
            keep_nms = nms(boxes + offsets.repeat(1, 4), scores_kept, self.iou_threshold)
            keep_nms = keep_nms[: self.max_det]

            boxes = boxes[keep_nms]
            scale = boxes.new_tensor([image_w, image_h, image_w, image_h])
            boxes = (boxes / scale).clamp(0.0, 1.0)
            cls_probs_norm = cls_probs_kept[keep_nms]
            cls_probs_norm = cls_probs_norm / cls_probs_norm.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            batch_boxes.append(boxes)
            batch_scores.append(scores_kept[keep_nms])
            batch_class_ids.append(cls_ids_kept[keep_nms])
            batch_class_probs.append(cls_probs_norm)
            batch_indices.append(torch.full((keep_nms.numel(),), b, dtype=torch.long, device=pred.device))

        if not batch_boxes:
            return {
                "yolo_boxes": pred.new_empty(0, 4),
                "yolo_scores": pred.new_empty(0),
                "yolo_class_ids": torch.empty(0, dtype=torch.long, device=pred.device),
                "yolo_class_probs": pred.new_empty(0, num_classes),
                "yolo_batch_indices": torch.empty(0, dtype=torch.long, device=pred.device),
            }

        return {
            "yolo_boxes": torch.cat(batch_boxes, dim=0),
            "yolo_scores": torch.cat(batch_scores, dim=0),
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




class F100ChunkedGLIPIntermediateAdapter(nn.Module):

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
        names = list(class_names)
        if len(names) != 100:
            raise ValueError("LVIS-F100 GLIP adapter requires exactly 100 classes")
        self.class_names = names
        self.max_det = int(max_det)
        self.hidden_dim = 256
        self.token_width = 256
        self.chunk_offsets = (0, 50)
        self.chunks = nn.ModuleList(
            [
                GLIPIntermediateAdapter(
                    glip_model,
                    names[offset : offset + 50],
                    score_threshold=score_threshold,
                    max_det=max_det,
                    force_eval=force_eval,
                    detach_outputs=detach_outputs,
                )
                for offset in self.chunk_offsets
            ]
        )
        self.caption_chunks = [chunk.caption for chunk in self.chunks]
        self.detach_outputs = bool(detach_outputs)

    def forward(self, images: Tensor | Sequence[Tensor]) -> Dict[str, Tensor]:
        outputs = []
        for offset, chunk in zip(self.chunk_offsets, self.chunks):
            row = chunk(images)
            if row["glip_scores"].numel():
                local_labels = row["glip_class_logits"][:, :50].argmax(1)
                local_values = row["glip_class_logits"].gather(1, local_labels[:, None])
                global_labels = local_labels + offset
                global_logits = row["glip_class_logits"].new_full(
                    (len(local_labels), self.token_width), -20.0
                )
                global_logits.scatter_(1, global_labels[:, None], local_values)
                row = dict(row)
                row["glip_class_logits"] = global_logits
            outputs.append(row)

        keys = (
            "glip_boxes",
            "glip_scores",
            "glip_roi_features",
            "glip_class_logits",
            "glip_batch_indices",
        )
        merged = {key: torch.cat([row[key] for row in outputs], 0) for key in keys}
        if merged["glip_scores"].numel():
            keep_parts = []
            for batch_id in merged["glip_batch_indices"].unique(sorted=True):
                candidates = torch.nonzero(
                    merged["glip_batch_indices"] == batch_id, as_tuple=False
                ).flatten()
                if len(candidates) > self.max_det:
                    order = merged["glip_scores"][candidates].topk(self.max_det).indices
                    candidates = candidates[order]
                keep_parts.append(candidates)
            keep = torch.cat(keep_parts, 0)
            merged = {key: value[keep] for key, value in merged.items()}
        if self.detach_outputs:
            merged = {key: value.detach() for key, value in merged.items()}
        return merged
