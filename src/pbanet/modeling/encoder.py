from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from monai.networks.blocks.dynunet_block import get_conv_layer
from monai.utils import ensure_tuple_rep

from .hfe import HybridFeatureExtractionBlock
from .patch import PatchEmbedding, PatchMerging


class EncoderStage(nn.Module):
    def __init__(
        self,
        spatial_dims: int,
        channels: int,
        input_resolution: Sequence[int],
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        mlp_ratio: float,
        qkv_bias: bool,
        drop_rate: float,
        attn_drop_rate: float,
        drop_path_rates: Sequence[float],
        norm_layer: type[nn.LayerNorm],
        use_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.hfe = HybridFeatureExtractionBlock(
            spatial_dims=spatial_dims,
            channels=channels,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path=drop_path_rates,
            norm_layer=norm_layer,
            refinement_norm="instance",
            use_checkpoint=use_checkpoint,
        )
        self.residual_projection = get_conv_layer(
            spatial_dims,
            channels,
            channels,
            kernel_size=1,
            stride=1,
            dropout=0.1,
            bias=False,
        )
        self.downsample = PatchMerging(
            dim=channels,
            norm_layer=norm_layer,
            spatial_dims=spatial_dims,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.residual_projection(self.hfe(x)) + x
        return self.downsample(x)


class HierarchicalEncoder(nn.Module):
    def __init__(
        self,
        img_size: Sequence[int] | int = (128, 128, 128),
        patch_size: Sequence[int] | int = 2,
        in_channels: int = 4,
        depths: Sequence[int] = (2, 2, 2, 2),
        feature_size: int = 48,
        num_heads: Sequence[int] = (3, 6, 12, 24),
        norm_layer: type[nn.LayerNorm] = nn.LayerNorm,
        spatial_dims: int = 3,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        image_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)
        if any(size != 2 for size in patch_size):
            raise ValueError("patch_size must be 2")
        if not (len(depths) == len(num_heads) == 4):
            raise ValueError("depths and num_heads must define four stages")
        self.patch_embedding = PatchEmbedding(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=feature_size,
            norm_layer=norm_layer,
            spatial_dims=spatial_dims,
        )
        self.position_dropout = nn.Dropout(p=drop_rate)
        drop_path_rates = [
            value.item() for value in torch.linspace(0, drop_path_rate, sum(depths))
        ]
        self.stages = nn.ModuleList()
        for index, (depth, heads) in enumerate(zip(depths, num_heads, strict=True)):
            channels = feature_size * 2**index
            resolution = tuple(
                size // patch // 2**index
                for size, patch in zip(image_size, patch_size, strict=True)
            )
            offset = sum(depths[:index])
            self.stages.append(
                EncoderStage(
                    spatial_dims=spatial_dims,
                    channels=channels,
                    input_resolution=resolution,
                    depth=depth,
                    num_heads=heads,
                    window_size=(8, 8, 8),
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rates=drop_path_rates[offset : offset + depth],
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                )
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.position_dropout(self.patch_embedding(x))
        features = [x]
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
