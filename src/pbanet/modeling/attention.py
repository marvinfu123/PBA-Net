from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class PositionEnhancedChannelAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        input_size: Sequence[int],
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        fourier_bands: int = 6,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.spatial_size = tuple(input_size)
        self.num_heads = int(num_heads)
        if self.channels % self.num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels_per_head = self.channels // self.num_heads
        self.logit_scale = nn.Parameter(
            torch.log(10 * torch.ones(self.num_heads, 1, 1))
        )
        self.token_norm = nn.LayerNorm(self.channels)
        self.residual_scale = nn.Parameter(torch.ones(1, 1, self.channels) * 1e-6)
        self.fourier_bands = int(fourier_bands)
        self.position_projection = nn.Linear(
            6 * self.fourier_bands, self.channels, bias=True
        )
        depth, height, width = self.spatial_size
        position_features = self._build_fourier_features(
            depth,
            height,
            width,
            self.fourier_bands,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.register_buffer("position_features", position_features, persistent=False)
        self.query_projection = nn.Linear(self.channels, self.channels, bias=qkv_bias)
        self.key_value_projection = nn.Linear(
            self.channels, 2 * self.channels, bias=qkv_bias
        )
        self.attention_dropout = (
            nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        )
        self.output_projection = nn.Conv3d(
            self.channels, self.channels, kernel_size=1, bias=True
        )
        self.output_dropout = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

    @staticmethod
    def _build_fourier_features(
        depth: int,
        height: int,
        width: int,
        bands: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        coordinates = [
            torch.linspace(-1.0, 1.0, steps=size, device=device, dtype=dtype)
            for size in (depth, height, width)
        ]
        grids = torch.meshgrid(*coordinates, indexing="ij")
        frequencies = [2.0**index * torch.pi for index in range(bands)]
        features = [
            function(frequency * grid)
            for grid in grids
            for frequency in frequencies
            for function in (torch.sin, torch.cos)
        ]
        return torch.stack(features, dim=-1).view(depth * height * width, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, received {channels}")
        token_count = depth * height * width
        tokens = x.view(batch, channels, token_count).transpose(1, 2).contiguous()
        position_embedding = self.position_projection(
            self.position_features.to(device=tokens.device, dtype=tokens.dtype)
        ).unsqueeze(0)
        tokens = tokens + position_embedding
        normalized_tokens = self.token_norm(tokens)
        queries = self.query_projection(normalized_tokens)
        keys, values = self.key_value_projection(normalized_tokens).chunk(2, dim=-1)
        queries = (
            queries.view(batch, token_count, self.num_heads, self.channels_per_head)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        keys = (
            keys.view(batch, token_count, self.num_heads, self.channels_per_head)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        values = (
            values.view(batch, token_count, self.num_heads, self.channels_per_head)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        queries_float = F.normalize(queries.float(), dim=-1, eps=1e-6)
        keys_float = F.normalize(keys.float(), dim=-1, eps=1e-6)
        logits = torch.matmul(queries_float, keys_float.transpose(-1, -2))
        maximum_scale = torch.log(
            torch.tensor(
                100.0,
                device=self.logit_scale.device,
                dtype=self.logit_scale.dtype,
            )
        )
        scale = torch.clamp(self.logit_scale, max=maximum_scale).exp()
        attention = torch.softmax(logits * scale.unsqueeze(0), dim=-1)
        attention = self.attention_dropout(attention)
        attended = torch.matmul(attention, values.float()).to(normalized_tokens.dtype)
        attended = (
            attended.permute(0, 3, 1, 2)
            .contiguous()
            .view(batch, token_count, self.channels)
        )
        tokens = tokens + self.residual_scale * attended
        output = (
            tokens.transpose(1, 2)
            .contiguous()
            .view(batch, self.channels, depth, height, width)
        )
        return self.output_dropout(self.output_projection(output))


class WindowSpatialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Sequence[int],
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = tuple(window_size)
        self.num_heads = int(num_heads)
        if self.dim % self.num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.head_dim = self.dim // self.num_heads
        self.logit_scale = nn.Parameter(
            torch.log(10 * torch.ones((self.num_heads, 1, 1)))
        )
        relative_position_index, relative_coordinates = self._relative_positions()
        self.register_buffer("relative_position_index", relative_position_index)
        self.register_buffer("relative_coordinates", relative_coordinates)
        self.position_bias = nn.Sequential(
            nn.Linear(len(self.window_size), 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_heads, bias=False),
        )
        self.query_projection = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.key_value_projection = nn.Linear(self.dim, 2 * self.dim, bias=qkv_bias)
        self.attention_dropout = nn.Dropout(attn_drop)
        self.output_projection = nn.Linear(self.dim, self.dim)
        self.output_dropout = nn.Dropout(proj_drop)

    def _relative_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        coordinate_axes = [torch.arange(size) for size in self.window_size]
        coordinates = torch.stack(torch.meshgrid(*coordinate_axes, indexing="ij"))
        flattened = torch.flatten(coordinates, 1)
        relative = flattened[:, :, None] - flattened[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        multipliers = []
        for index in range(len(self.window_size)):
            multiplier = 1
            for size in self.window_size[index + 1 :]:
                multiplier *= 2 * size - 1
            multipliers.append(multiplier)
        for axis, size in enumerate(self.window_size):
            relative[:, :, axis] += size - 1
            relative[:, :, axis] *= multipliers[axis]
        relative_position_index = relative.sum(-1)
        relative_axes = [
            torch.arange(-(size - 1), size, dtype=torch.float32)
            for size in self.window_size
        ]
        relative_coordinates = torch.stack(
            torch.meshgrid(*relative_axes, indexing="ij"), dim=-1
        ).unsqueeze(0)
        for axis, size in enumerate(self.window_size):
            relative_coordinates[..., axis] /= size - 1
        relative_coordinates *= 8
        relative_coordinates = (
            torch.sign(relative_coordinates)
            * torch.log2(torch.abs(relative_coordinates) + 1.0)
            / np.log2(8)
        )
        return relative_position_index, relative_coordinates

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        batch, token_count, channels = x.shape
        queries = (
            self.query_projection(x)
            .reshape(batch, token_count, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        key_values = (
            self.key_value_projection(x)
            .reshape(batch, token_count, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        keys, values = key_values.unbind(0)
        attention = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).transpose(
            -2, -1
        )
        maximum_scale = torch.log(torch.tensor(100.0, device=self.logit_scale.device))
        scale = torch.clamp(self.logit_scale, max=maximum_scale).exp()
        attention = attention * scale
        bias_table = self.position_bias(self.relative_coordinates).view(
            -1, self.num_heads
        )
        relative_bias = bias_table[
            self.relative_position_index.clone()[:token_count, :token_count].reshape(-1)
        ].reshape(token_count, token_count, -1)
        relative_bias = relative_bias.permute(2, 0, 1).contiguous()
        attention = attention + 16 * torch.sigmoid(relative_bias).unsqueeze(0)
        if mask is not None:
            window_count = mask.shape[0]
            attention = attention.view(
                batch // window_count,
                window_count,
                self.num_heads,
                token_count,
                token_count,
            )
            attention = attention + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.view(-1, self.num_heads, token_count, token_count)
        attention = self.attention_dropout(torch.softmax(attention, dim=-1)).to(
            values.dtype
        )
        output = (
            (attention @ values).transpose(1, 2).reshape(batch, token_count, channels)
        )
        return self.output_dropout(self.output_projection(output))
