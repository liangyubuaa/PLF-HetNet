from __future__ import annotations
from torch import nn

class PreNormTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, norm_first=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_first = norm_first

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if not self.norm_first:
            return super().forward(src, src_mask=src_mask,
                                   src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        normalized = self.norm1(src)
        attended = self.self_attn(
            normalized, normalized, normalized, attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask, need_weights=False, is_causal=is_causal,
        )[0]
        x = src + self.dropout1(attended)
        hidden = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
        return x + self.dropout2(hidden)
