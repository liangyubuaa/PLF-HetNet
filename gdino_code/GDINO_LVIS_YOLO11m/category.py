from __future__ import annotations
from typing import Optional
import torch
from torch import Tensor,nn

class GroundingDINOCategoryMappingModule(nn.Module):

    def __init__(
        self,
        gd_dim: int,
        num_tokens: int,
        num_dataset_classes: int,
        hidden_dim: int,
        gd_num_labels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_dataset_classes = num_dataset_classes
        self.hidden_dim = hidden_dim

        self.query_proj = nn.Linear(gd_dim, hidden_dim)
        self.token_proj = nn.Sequential(nn.Linear(num_tokens, hidden_dim), nn.GELU())
        self.score_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU())
        self.label_embedding = (
            nn.Embedding(gd_num_labels, hidden_dim) if gd_num_labels is not None else None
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
        gd_query_embeddings: Tensor,
        gd_class_logits: Tensor,
        gd_scores: Tensor,
        gd_label_ids: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:

        if gd_query_embeddings.ndim != 2:
            raise ValueError("gd_query_embeddings must be [M, gd_dim]")
        if gd_class_logits.ndim != 2 or gd_class_logits.size(0) != gd_query_embeddings.size(0):
            raise ValueError("gd_class_logits must be [M, T] and match GroundingDINO queries")
        if gd_scores.ndim != 1 or gd_scores.size(0) != gd_query_embeddings.size(0):
            raise ValueError("gd_scores must be [M] and match GroundingDINO queries")



        gd_class_logits = torch.nan_to_num(gd_class_logits, nan=0.0, posinf=20.0, neginf=-20.0)
        parts = [
            self.query_proj(gd_query_embeddings),
            self.token_proj(gd_class_logits),
            self.score_proj(gd_scores.unsqueeze(-1)),
        ]
        if self.label_embedding is not None:
            if gd_label_ids is None:
                label_token = gd_query_embeddings.new_zeros(gd_query_embeddings.size(0), self.hidden_dim)
            else:
                label_token = self.label_embedding(gd_label_ids.long())
            parts.append(label_token)

        gd_semantic_tokens = self.semantic_mlp(torch.cat(parts, dim=-1))
        mapped_class_logits = self.class_head(gd_semantic_tokens)
        mapped_class_probs = mapped_class_logits.softmax(dim=-1)
        return mapped_class_logits, mapped_class_probs, gd_semantic_tokens

class SemanticCOCOCategory(GroundingDINOCategoryMappingModule):
    def __init__(self,width=256,prior_probability=.95):
        super().__init__(256,256,100,width)
        self.prior_probability=float(prior_probability)
    def forward(self,gd_query_embeddings,gd_token_logits,gd_scores,gd_class_probabilities):
        raw_logits,_,semantic=super().forward(gd_query_embeddings,gd_token_logits,gd_scores)
        labels=gd_class_probabilities.argmax(1)
        prior=raw_logits.new_full(raw_logits.shape,(1.-self.prior_probability)/99.)
        prior.scatter_(1,labels[:,None],self.prior_probability)
        logits=prior.log()+raw_logits;probs=logits.softmax(-1)
        return probs.argmax(-1),logits,probs,semantic
