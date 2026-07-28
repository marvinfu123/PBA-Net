from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.utils.checkpoint as checkpoint
from torch import nn
from monai.networks.blocks import UnetrBasicBlock
from monai.utils import ensure_tuple_rep

from .attention import PositionEnhancedChannelAttention
from .transformer import ResolutionAdaptiveSpatialAttention


class HybridFeatureExtractionBlock(nn.Module):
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
        drop_path: Sequence[float] | float,
        norm_layer: type[nn.LayerNorm],
        refinement_norm: tuple | str,
        use_checkpoint: bool,
        checkpoint_block: bool = False,
    ) -> None:
        super().__init__()
        self.checkpoint_block = checkpoint_block
        self.channel_attention = nn.ModuleList(
            [
                PositionEnhancedChannelAttention(
                    channels=channels,
                    input_size=input_resolution,
                    num_heads=num_heads,
                    qkv_bias=True,
                    attn_drop=attn_drop_rate,
                    proj_drop=drop_rate,
                )
                for _ in range(2)
            ]
        )
        self.spatial_normalization = norm_layer(channels)
        self.spatial_attention = ResolutionAdaptiveSpatialAttention(
            dim=channels,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=ensure_tuple_rep(window_size, spatial_dims),
            drop_path=drop_path,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            norm_layer=norm_layer,
            use_checkpoint=use_checkpoint,
        )
        self.local_refinement = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            norm_name=refinement_norm,
            res_block=True,
        )
        self.refinement_projection = nn.Sequential(
            nn.Dropout3d(0.1, False),
            nn.Conv3d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_features = x
        for attention in self.channel_attention:
            if self.checkpoint_block:
                channel_features = checkpoint.checkpoint(
                    attention,
                    channel_features.contiguous(),
                    use_reentrant=False,
                )
            else:
                channel_features = attention(channel_features.contiguous())
        batch, channels, depth, height, width = channel_features.shape
        tokens = channel_features.flatten(2).transpose(1, 2).contiguous()
        tokens = self.spatial_normalization(tokens)
        spatial_input = (
            tokens.transpose(1, 2)
            .contiguous()
            .view(batch, channels, depth, height, width)
        )
        if self.checkpoint_block:
            spatial_features = checkpoint.checkpoint(
                self.spatial_attention,
                spatial_input.contiguous(),
                use_reentrant=False,
            )
        else:
            spatial_features = self.spatial_attention(spatial_input.contiguous())
        refined = self.local_refinement(spatial_features)
        return spatial_features + self.refinement_projection(refined)
