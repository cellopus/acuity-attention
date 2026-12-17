"""Rotary position embeddings (1D, sequence position).

``RoPECache`` keeps cos/sin in **non-persistent** buffers:
``nn.Module.to_empty(device=...)`` leaves those as empty storage, so
``init_weights`` / checkpoint ``load`` must call ``reset_buffers()`` after the
meta → to_empty → init flow.
"""

import torch
from torch import nn, Tensor


class RoPECache(nn.Module):
    """1D rotary position embedding for causal sequences. ``[B, T, H, D]`` in / out."""

    def __init__(self, dim_rope: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim_rope = dim_rope
        self.max_seq_len = max_seq_len
        self.base = base
        self.cos = nn.Buffer(torch.empty(max_seq_len, dim_rope // 2, dtype=torch.bfloat16), persistent=False)
        self.sin = nn.Buffer(torch.empty(max_seq_len, dim_rope // 2, dtype=torch.bfloat16), persistent=False)
        self.reset_buffers()

    @torch.no_grad()
    def reset_buffers(self) -> None:
        device = self.cos.device
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim_rope, 2, device=device).float() / self.dim_rope))
        freqs = torch.outer(torch.arange(self.max_seq_len, device=device).float(), inv_freq)
        self.cos.copy_(freqs.cos().to(self.cos.dtype))
        self.sin.copy_(freqs.sin().to(self.sin.dtype))

    def forward(self, x: Tensor, pos_start: int = 0) -> Tensor:
        """``x``: ``[B, T, H, D]``. ``pos_start`` offsets the position ids
        (0 for every caller in this repository)."""
        B, T, H, D = x.shape
        d_rope = min(D, self.dim_rope)
        pos_ids = torch.arange(pos_start, pos_start + T, device=x.device).expand(B, T)
        cos = self.cos[pos_ids, :d_rope // 2].unsqueeze(2)
        sin = self.sin[pos_ids, :d_rope // 2].unsqueeze(2)
        x_rope = x[..., :d_rope]
        x1, x2 = x_rope.chunk(2, dim=-1)
        x_rotated = torch.empty_like(x_rope)
        x_rotated[..., :d_rope // 2] = x1 * cos - x2 * sin
        x_rotated[..., d_rope // 2:] = x1 * sin + x2 * cos
        if D > d_rope:
            x_rotated = torch.cat([x_rotated, x[..., d_rope:]], dim=-1)
        return x_rotated
