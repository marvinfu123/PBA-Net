from __future__ import annotations

from collections.abc import Sequence

import torch.nn.functional as F
from torch import nn
from monai.utils import ensure_tuple_rep


class PatchMerging(nn.Module):
    def __init__(
        self,
        dim: int,
        norm_layer: type[nn.LayerNorm] = nn.LayerNorm,
        spatial_dims: int = 3,
    ) -> None:
        super().__init__()
        if spatial_dims != 3:
            raise ValueError("spatial_dims must be 3")
        self.reduction = nn.Conv3d(dim, dim * 2, kernel_size=3, stride=2, padding=1)
        self.activation = nn.GELU()
        self.normalization = norm_layer(dim * 2)

    def forward(self, x):
        x = self.activation(self.reduction(x))
        batch, channels, depth, height, width = x.shape
        tokens = self.normalization(x.flatten(2).transpose(1, 2).contiguous())
        return (
            tokens.transpose(1, 2)
            .contiguous()
            .view(batch, channels, depth, height, width)
        )


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        patch_size: Sequence[int] | int = 2,
        in_channels: int = 1,
        embed_dim: int = 48,
        norm_layer: type[nn.LayerNorm] = nn.LayerNorm,
        spatial_dims: int = 3,
    ) -> None:
        super().__init__()
        if spatial_dims != 3:
            raise ValueError("spatial_dims must be 3")
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.initial_projection = nn.Conv3d(
            in_channels, embed_dim // 2, kernel_size=3, stride=patch_size, padding=1
        )
        self.initial_activation = nn.GELU()
        self.initial_normalization = norm_layer(embed_dim // 2)
        self.refinement_projection = nn.Conv3d(
            embed_dim // 2, embed_dim, kernel_size=3, stride=1, padding=1
        )
        self.refinement_activation = nn.GELU()
        self.refinement_normalization = norm_layer(embed_dim)

    @staticmethod
    def _normalize(x, normalization):
        batch, channels, depth, height, width = x.shape
        tokens = normalization(x.flatten(2).transpose(1, 2).contiguous())
        return (
            tokens.transpose(1, 2)
            .contiguous()
            .view(batch, channels, depth, height, width)
        )

    def forward(self, x):
        shape = x.size()
        if len(shape) != 5:
            raise ValueError(f"expected a 5D tensor, received shape {tuple(shape)}")
        _, _, depth, height, width = shape
        padding = (
            0,
            (-width) % self.patch_size[2],
            0,
            (-height) % self.patch_size[1],
            0,
            (-depth) % self.patch_size[0],
        )
        x = F.pad(x, padding)
        x = self.initial_activation(self.initial_projection(x))
        x = self._normalize(x, self.initial_normalization)
        x = self.refinement_activation(self.refinement_projection(x))
        return self._normalize(x, self.refinement_normalization)
