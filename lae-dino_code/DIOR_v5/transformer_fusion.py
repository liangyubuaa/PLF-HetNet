
import torch

from .fusion import CrossModalTransformerFusion


class TransformerFusion(CrossModalTransformerFusion):

    def _mix_candidate_tokens(
        self,
        prior,
        roi,
        reliability,
        semantic,
        query,
        geometry,
        valid,
        source,
        batch_indices,
    ):
        mask = torch.ones((len(prior), 6), dtype=torch.bool, device=prior.device)
        mask[:, 2:5] = valid[:, None]
        local = torch.stack((prior, roi, reliability), dim=1)
        remote = torch.stack((semantic, query, geometry), dim=1)
        rows = valid.nonzero(as_tuple=False).flatten()
        if len(rows):
            update = self.yolo_gd_cross_attn(
                local[rows], remote[rows], remote[rows], need_weights=False
            )[0]
            local = local.clone()
            local[rows] = self.cross_attn_norm(local[rows] + update)
        sequence = torch.stack(
            (local[:, 0], local[:, 1], semantic, query, geometry, local[:, 2]),
            dim=1,
        )
        sequence = sequence + self.type_embedding[None, :, :] + source[:, None, :]
        sequence = torch.where(mask[:, :, None], sequence, torch.zeros_like(sequence))
        encoded = self.encoder(sequence, src_key_padding_mask=~mask)
        fused = (encoded * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self._apply_detection_memory(fused, batch_indices)
