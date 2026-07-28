from __future__ import annotations

from typing import Any

from monai import transforms

from .distance import ValidateDistanceMapd


def build_transforms(config: dict[str, Any], training: bool):
    roi = tuple(config["roi_size"])
    if training:
        keys = ["image", "label", "distance_map"]
        return transforms.Compose(
            [
                transforms.LoadImaged(keys=keys, ensure_channel_first=True),
                transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
                ValidateDistanceMapd(len(config["class_names"])),
                transforms.CropForegroundd(
                    keys=keys, source_key="image", allow_smaller=True
                ),
                transforms.SpatialPadd(keys=["image", "label"], spatial_size=roi),
                transforms.SpatialPadd(
                    keys="distance_map", spatial_size=roi, value=float("inf")
                ),
                transforms.RandSpatialCropd(keys=keys, roi_size=roi, random_size=False),
                transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=0),
                transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=1),
                transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=2),
                transforms.NormalizeIntensityd(
                    keys="image", nonzero=True, channel_wise=True
                ),
                transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.1),
                transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.1),
                transforms.EnsureTyped(keys=keys, track_meta=True),
            ]
        )
    return transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"], ensure_channel_first=True),
            transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
            transforms.NormalizeIntensityd(
                keys="image", nonzero=True, channel_wise=True
            ),
            transforms.EnsureTyped(keys=["image", "label"], track_meta=True),
        ]
    )
