from __future__ import annotations

from typing import Any, Mapping

import torch
from monai.transforms import MapTransform


class ValidateDistanceMapd(MapTransform):
    def __init__(self, channels: int) -> None:
        super().__init__(["label", "distance_map"])
        self.channels = channels

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(data)
        label = torch.as_tensor(result["label"])
        distance_map = torch.as_tensor(result["distance_map"])
        if distance_map.ndim != label.ndim:
            raise ValueError("distance_map and label must have the same rank")
        if distance_map.shape[0] != self.channels:
            raise ValueError(
                f"distance_map must contain {self.channels} foreground channels"
            )
        if distance_map.shape[1:] != label.shape[1:]:
            raise ValueError("distance_map and label must share the same spatial grid")
        if torch.isnan(distance_map).any() or torch.any(distance_map < 0):
            raise ValueError("distance_map must contain non-negative distances")
        label_affine = getattr(result["label"], "affine", None)
        distance_affine = getattr(result["distance_map"], "affine", None)
        if label_affine is not None and distance_affine is not None:
            if not torch.allclose(
                torch.as_tensor(label_affine, dtype=torch.float64),
                torch.as_tensor(distance_affine, dtype=torch.float64),
                rtol=1e-5,
                atol=1e-5,
            ):
                raise ValueError("distance_map and label must share the same affine")
        return result
