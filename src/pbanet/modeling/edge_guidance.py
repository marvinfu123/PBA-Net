from __future__ import annotations

from torch import Tensor, nn


class EdgeAwareGuidanceModule(nn.Module):
    def forward(
        self,
        skip_feature: Tensor,
        upsampled_feature: Tensor,
    ) -> Tensor:
        ...
