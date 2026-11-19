from __future__ import annotations
from typing import Optional
import torch
from torch import Tensor,nn

class GLIPCategoryMappingModule(nn.Module):

    def __init__(
        self,
        glip_dim: int,
        num_tokens: int,
        num_dataset_classes: int,
        hidden_dim: int,
        glip_num_labels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_dataset_classes = num_dataset_classes
        self.hidden_dim = hidden_dim

        self.query_proj = nn.Linear(glip_dim, hidden_dim)
        self.token_proj = nn.Sequential(nn.Linear(num_tokens, hidden_dim), nn.GELU())
        self.score_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU())
        self.label_embedding = (
            nn.Embedding(glip_num_labels, hidden_dim) if glip_num_labels is not None else None
        )
        semantic_in_dim = hidden_dim * (4 if self.label_embedding is not None else 3)
        self.semantic_mlp = nn.Sequential(
            nn.Linear(semantic_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.class_head = nn.Linear(hidden_dim, num_dataset_classes)

    def forward(
        self,
        glip_roi_features: Tensor,
        glip_class_logits: Tensor,
        glip_scores: Tensor,
        glip_label_ids: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:

        if glip_roi_features.ndim != 2:
            raise ValueError("glip_roi_features must be [M, glip_dim]")
        if glip_class_logits.ndim != 2 or glip_class_logits.size(0) != glip_roi_features.size(0):
            raise ValueError("glip_class_logits must be [M, T] and match GLIP queries")
        if glip_scores.ndim != 1 or glip_scores.size(0) != glip_roi_features.size(0):
            raise ValueError("glip_scores must be [M] and match GLIP queries")



        glip_class_logits = torch.nan_to_num(glip_class_logits, nan=0.0, posinf=20.0, neginf=-20.0)
        parts = [
            self.query_proj(glip_roi_features),
            self.token_proj(glip_class_logits),
            self.score_proj(glip_scores.unsqueeze(-1)),
        ]
        if self.label_embedding is not None:
            if glip_label_ids is None:
                label_token = glip_roi_features.new_zeros(glip_roi_features.size(0), self.hidden_dim)
            else:
                label_token = self.label_embedding(glip_label_ids.long())
            parts.append(label_token)

        glip_semantic_tokens = self.semantic_mlp(torch.cat(parts, dim=-1))
        mapped_class_logits = self.class_head(glip_semantic_tokens)
        mapped_class_probs = mapped_class_logits.softmax(dim=-1)
        return mapped_class_logits, mapped_class_probs, glip_semantic_tokens

class SemanticF100Category(GLIPCategoryMappingModule):
    def __init__(self,width=256,prior_probability=.95):
        super().__init__(256,256,100,width,glip_num_labels=100)
        self.prior_probability=float(prior_probability)
    def forward(self,glip_roi_features,glip_class_logits,glip_scores):
        raw_logits,_,semantic=super().forward(glip_roi_features,glip_class_logits,glip_scores)
        labels=glip_class_logits[:,:100].argmax(1)
        prior=raw_logits.new_full(raw_logits.shape,(1.-self.prior_probability)/99.)
        prior.scatter_(1,labels[:,None],self.prior_probability)
        logits=prior.log()+raw_logits
        probs=logits.softmax(-1)
        return probs.argmax(-1),logits,probs,semantic

SemanticCOCOCategory = SemanticF100Category
