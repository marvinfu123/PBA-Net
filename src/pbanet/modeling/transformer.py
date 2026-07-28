from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from torch import nn
from torch.nn import LayerNorm
from monai.networks.layers import DropPath
from monai.networks.nets.swin_unetr import (
    compute_mask,
    window_partition,
    window_reverse,
)

from .attention import WindowSpatialAttention


class SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_size: int, mlp_dim: int, dropout_rate: float = 0.0):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, mlp_dim)
        self.gate_proj = nn.Linear(hidden_size, mlp_dim)
        self.act = nn.SiLU()
        self.down_proj = nn.Linear(mlp_dim, hidden_size)
        self.drop = (
            nn.Dropout(dropout_rate)
            if dropout_rate and dropout_rate > 0
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.up_proj(x)
        gated = self.act(self.gate_proj(x)) * projected
        return self.down_proj(self.drop(gated))


class SwinSpatialAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Sequence[int],
        num_heads: int,
        window_size: Sequence[int],
        shift_size: Sequence[int],
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size
        self.use_checkpoint = use_checkpoint
        if min(self.input_resolution) <= min(self.window_size):
            self.window_size = tuple((min(self.input_resolution) for _ in window_size))
            self.shift_size = tuple((0 for _ in shift_size))
        self.norm1 = norm_layer(dim)
        self.attention = WindowSpatialAttention(
            dim,
            num_heads=num_heads,
            window_size=self.window_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.feed_forward = SwiGLUFeedForward(
            hidden_size=dim, mlp_dim=mlp_hidden_dim, dropout_rate=drop
        )

    def _forward_attention(self, x, mask_matrix):
        x_shape = x.size()
        if len(x_shape) == 5:
            b, d, h, w, c = x.shape
            window_size = self.window_size
            shift_size = self.shift_size
            pad_l = pad_t = pad_d0 = 0
            pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
            pad_b = (window_size[1] - h % window_size[1]) % window_size[1]
            pad_r = (window_size[2] - w % window_size[2]) % window_size[2]
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b, pad_d0, pad_d1))
            _, dp, hp, wp, _ = x.shape
            dims = [b, dp, hp, wp]
        elif len(x_shape) == 4:
            b, h, w, c = x.shape
            window_size = self.window_size
            shift_size = self.shift_size
            pad_l = pad_t = 0
            pad_b = (window_size[0] - h % window_size[0]) % window_size[0]
            pad_r = (window_size[1] - w % window_size[1]) % window_size[1]
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
            _, hp, wp, _ = x.shape
            dims = [b, hp, wp]
        if any((i > 0 for i in shift_size)):
            if len(x_shape) == 5:
                shifted_x = torch.roll(
                    x,
                    shifts=(-shift_size[0], -shift_size[1], -shift_size[2]),
                    dims=(1, 2, 3),
                )
            elif len(x_shape) == 4:
                shifted_x = torch.roll(
                    x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2)
                )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        x_windows = window_partition(shifted_x, window_size)
        attn_windows = self.attention(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, *window_size + (c,))
        shifted_x = window_reverse(attn_windows, window_size, dims)
        if any((i > 0 for i in shift_size)):
            if len(x_shape) == 5:
                x = torch.roll(
                    shifted_x,
                    shifts=(shift_size[0], shift_size[1], shift_size[2]),
                    dims=(1, 2, 3),
                )
            elif len(x_shape) == 4:
                x = torch.roll(
                    shifted_x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2)
                )
        else:
            x = shifted_x
        if len(x_shape) == 5:
            if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
                x = x[:, :d, :h, :w, :].contiguous()
        elif len(x_shape) == 4:
            if pad_r > 0 or pad_b > 0:
                x = x[:, :h, :w, :].contiguous()
        return x

    def _forward_feed_forward(self, x):
        return self.feed_forward(x)

    def forward(self, x, mask_matrix):
        shortcut = x
        if self.use_checkpoint:
            x = checkpoint.checkpoint(
                self._forward_attention, x, mask_matrix, use_reentrant=False
            )
        else:
            x = self._forward_attention(x, mask_matrix)
        x = shortcut + self.drop_path(self.norm1(x))
        if self.use_checkpoint:
            y = checkpoint.checkpoint(
                self._forward_feed_forward, x, use_reentrant=False
            )
        else:
            y = self._forward_feed_forward(x)
        x = x + self.drop_path(self.norm2(y))
        return x


class ResolutionAdaptiveSpatialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Sequence[int],
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        drop_path: Sequence[float] | float,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer: type[LayerNorm] = nn.LayerNorm,
        downsample: nn.Module | None = None,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(size // 2 for size in window_size)
        no_shift = tuple(0 for _ in window_size)
        self.blocks = nn.ModuleList(
            [
                SwinSpatialAttentionBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=self.window_size,
                    shift_size=no_shift if index % 2 == 0 else self.shift_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[index]
                        if isinstance(drop_path, Sequence)
                        else drop_path
                    ),
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                )
                for index in range(depth)
            ]
        )
        self.downsample = downsample
        if callable(self.downsample):
            self.downsample = downsample(
                dim=dim, norm_layer=norm_layer, spatial_dims=len(self.window_size)
            )
        self._initialize_residual_norms()

    def _initialize_residual_norms(self) -> None:
        for block in self.blocks:
            if block.norm1.bias is not None:
                nn.init.constant_(block.norm1.bias, 0)
            if block.norm1.weight is not None:
                nn.init.constant_(block.norm1.weight, 0)
            if block.norm2.bias is not None:
                nn.init.constant_(block.norm2.bias, 0)
            if block.norm2.weight is not None:
                nn.init.constant_(block.norm2.weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.size()
        if len(shape) == 5:
            batch, _, depth, height, width = shape
            x = rearrange(x, "b c d h w -> b d h w c")
            padded_size = [
                int(np.ceil(size / window)) * window
                for size, window in zip(
                    (depth, height, width), self.window_size, strict=True
                )
            ]
            attention_mask = compute_mask(
                padded_size, self.window_size, self.shift_size, x.device
            )
            for block in self.blocks:
                x = block(x, attention_mask)
            x = x.view(batch, depth, height, width, -1)
            if self.downsample is not None:
                x = self.downsample(x)
            return rearrange(x, "b d h w c -> b c d h w")
        batch, _, height, width = shape
        x = rearrange(x, "b c h w -> b h w c")
        padded_size = [
            int(np.ceil(size / window)) * window
            for size, window in zip((height, width), self.window_size, strict=True)
        ]
        attention_mask = compute_mask(
            padded_size, self.window_size, self.shift_size, x.device
        )
        for block in self.blocks:
            x = block(x, attention_mask)
        x = x.view(batch, height, width, -1)
        if self.downsample is not None:
            x = self.downsample(x)
        return rearrange(x, "b h w c -> b c h w")
