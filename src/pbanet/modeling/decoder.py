from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from monai.networks.blocks import UnetOutBlock, UnetrBasicBlock
from monai.utils import ensure_tuple_rep

from .edge_guidance import EdgeAwareGuidanceModule
from .hfe import HybridFeatureExtractionBlock


class DecoderStage(nn.Module):
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        upsample_kernel_size: int,
        norm_name: tuple | str,
        input_resolution: Sequence[int],
        depth: int,
        num_heads: int,
        window_size: Sequence[int],
        mlp_ratio: float,
        qkv_bias: bool,
        drop_rate: float,
        attn_drop_rate: float,
        drop_path_rate: float,
        use_checkpoint: bool,
    ) -> None:
        super().__init__()
        upsample_size = ensure_tuple_rep(upsample_kernel_size, spatial_dims)
        self.upsample = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=upsample_size,
            stride=upsample_size,
        )
        self.skip_refinement = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        drop_path_rates = [
            value.item() for value in torch.linspace(0, drop_path_rate, depth)
        ]
        self.hfe = HybridFeatureExtractionBlock(
            spatial_dims=spatial_dims,
            channels=out_channels,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path=drop_path_rates,
            norm_layer=nn.LayerNorm,
            refinement_norm=norm_name,
            use_checkpoint=use_checkpoint,
            checkpoint_block=use_checkpoint,
        )

    def forward(
        self,
        decoder_feature: torch.Tensor,
        skip_feature: torch.Tensor,
    ) -> torch.Tensor:
        fused = self.upsample(decoder_feature) + skip_feature
        return self.hfe(self.skip_refinement(fused))


class ProgressiveDecoder(nn.Module):
    def __init__(
        self,
        img_size: Sequence[int] | int,
        feature_size: int,
        out_channels: int,
        depths: Sequence[int],
        num_heads: Sequence[int],
        norm_name: tuple | str,
        drop_rate: float,
        attn_drop_rate: float,
        dropout_path_rate: float,
        spatial_dims: int,
        mlp_ratio: float,
        qkv_bias: bool,
        use_checkpoint: bool,
    ) -> None:
        super().__init__()
        image_size = ensure_tuple_rep(img_size, spatial_dims)
        if not (len(depths) == len(num_heads) == 4):
            raise ValueError("depths and num_heads must define four stages")
        self.stages = nn.ModuleList(
            [
                DecoderStage(
                    spatial_dims=spatial_dims,
                    in_channels=feature_size * 2 ** (level + 1),
                    out_channels=feature_size * 2**level,
                    upsample_kernel_size=2,
                    norm_name=norm_name,
                    input_resolution=tuple(
                        size // 2 ** (level + 1) for size in image_size
                    ),
                    depth=depths[level],
                    num_heads=num_heads[level],
                    window_size=(8, 8, 8),
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dropout_path_rate,
                    use_checkpoint=use_checkpoint,
                )
                for level in reversed(range(4))
            ]
        )
        self.layer0_upsample = nn.ConvTranspose3d(
            feature_size,
            feature_size,
            kernel_size=2,
            stride=2,
        )
        self.edge_guidance = EdgeAwareGuidanceModule()
        self.segmentation_head = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=out_channels,
        )

    def forward(
        self,
        encoder_features: list[torch.Tensor],
        layer0_skip: torch.Tensor,
    ) -> torch.Tensor:
        x = encoder_features[-1]
        skip_features = reversed(encoder_features[:-1])
        for stage, skip_feature in zip(self.stages, skip_features, strict=True):
            x = stage(x, skip_feature)
        upsampled_feature = self.layer0_upsample(x)
        x = self.edge_guidance(layer0_skip, upsampled_feature)
        return self.segmentation_head(x)
