import torch
from torch import nn
from torch.nn import functional as F
from .candidate_mixers import BSplineKANLayer, Mamba1Reference


def associative_selective_scan(u, delta, A, B, C, D, z=None, chunk_size=64):
    if u.shape[1] == 0:
        return u.clone()
    state = u.new_zeros(u.shape[0], u.shape[2], A.shape[1])
    outputs = []
    for begin in range(0, u.shape[1], chunk_size):
        end = min(begin + chunk_size, u.shape[1])
        ut = u[:, begin:end]
        dt = delta[:, begin:end]
        pa = torch.exp(dt[:, :, :, None] * A[None, None, :, :])
        pb = (dt * ut)[:, :, :, None] * B[:, begin:end, None, :]
        offset = 1
        while offset < end - begin:
            tail_b = pb[:, offset:] + pa[:, offset:] * pb[:, :-offset]
            tail_a = pa[:, offset:] * pa[:, :-offset]
            pb = torch.cat((pb[:, :offset], tail_b), dim=1)
            pa = torch.cat((pa[:, :offset], tail_a), dim=1)
            offset *= 2
        hidden = pb + pa * state[:, None, :, :]
        y = (hidden * C[:, begin:end, None, :]).sum(-1) + D[None, None, :] * ut
        if z is not None:
            y = y * F.silu(z[:, begin:end])
        outputs.append(y)
        state = hidden[:, -1]
    return torch.cat(outputs, dim=1)


class ParallelMamba1(Mamba1Reference):
    def forward(self, x, mask=None):
        if mask is not None and not bool(mask.all()):
            raise ValueError("Image memory accepts only real candidates")
        xz = self.in_proj(x)
        u, z = xz.chunk(2, -1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2))
        dt, B, C = torch.split(
            self.x_proj(u), [self.dt_rank, self.state_size, self.state_size], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))
        return self.out_proj(
            associative_selective_scan(u, dt, -self.A_log.exp(), B, C, self.D, z)
        )


class SetMemory(nn.Module):
    def __init__(self, kind, width=256, dropout=.1):
        super().__init__()
        if kind not in ("kan", "mlp"):
            raise ValueError(kind)
        hidden = 171 if kind == "kan" else 1536
        layer = BSplineKANLayer if kind == "kan" else nn.Linear
        self.input_norm = nn.LayerNorm(width)
        self.latent_norm = nn.LayerNorm(hidden)
        self.map1 = layer(width, hidden)
        self.map2 = layer(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.shape[1] == 0:
            return x.clone()
        h = self.map1(torch.tanh(self.input_norm(x)))
        h = torch.tanh(self.latent_norm(h + h.mean(1, keepdim=True)))
        return x + self.dropout(self.map2(self.dropout(h)))


class MambaMemory(nn.Module):
    def __init__(self, width=256, inner_width=224, dropout=.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(width)
        self.compress = nn.Linear(width, inner_width)
        self.latent_norm = nn.LayerNorm(inner_width)
        self.forward_block = ParallelMamba1(inner_width)
        self.backward_block = ParallelMamba1(inner_width)
        self.expand = nn.Linear(inner_width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.shape[1] == 0:
            return x.clone()
        h = self.latent_norm(self.compress(self.input_norm(x)))
        update = .5 * (
            self.forward_block(h) + self.backward_block(h.flip(1)).flip(1)
        )
        return x + self.dropout(self.expand(update))


def build_memory(kind, width=256, dropout=.1):
    if kind == "mamba":
        return MambaMemory(width, dropout=dropout)
    return SetMemory(kind, width, dropout)
