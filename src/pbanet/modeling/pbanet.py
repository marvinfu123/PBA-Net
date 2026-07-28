from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from monai.networks.blocks import UnetrBasicBlock

from .decoder import ProgressiveDecoder
from .encoder import HierarchicalEncoder


class PBANet(nn.Module):
    def __init__(
        self,
        img_size: Sequence[int] | int = (128, 128, 128),
        in_channels: int = 4,
        out_channels: int = 3,
        depths: Sequence[int] = (2, 2, 2, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        feature_size: int = 48,
        norm_name: tuple | str = "instance",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
        spatial_dims: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if spatial_dims != 3:
            raise ValueError("spatial dimension should be 3")
        for name, value in (
            ("drop_rate", drop_rate),
            ("attn_drop_rate", attn_drop_rate),
            ("dropout_path_rate", dropout_path_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} should be between 0 and 1")
        self.shallow_feature_extractor = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.encoder = HierarchicalEncoder(
            img_size=img_size,
            patch_size=2,
            in_channels=in_channels,
            depths=depths,
            feature_size=feature_size,
            num_heads=num_heads,
            norm_layer=nn.LayerNorm,
            spatial_dims=spatial_dims,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dropout_path_rate,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            use_checkpoint=use_checkpoint,
        )
        self.decoder = ProgressiveDecoder(
            img_size=img_size,
            feature_size=feature_size,
            out_channels=out_channels,
            depths=depths,
            num_heads=num_heads,
            norm_name=norm_name,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
            spatial_dims=spatial_dims,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            use_checkpoint=use_checkpoint,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer0_skip = self.shallow_feature_extractor(x)
        encoder_features = self.encoder(x)
        return self.decoder(encoder_features, layer0_skip)
