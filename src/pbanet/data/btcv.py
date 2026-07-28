from __future__ import annotations

from typing import Any

from monai import transforms

from .distance import ValidateDistanceMapd


def build_transforms(config: dict[str, Any], training: bool):
    roi = tuple(config["roi_size"])
    spacing = tuple(config["spacing"])
    intensity = config["intensity"]
    sample_keys = ["image", "label"]
    spatial_keys = list(sample_keys)
    if training:
        sample_keys.append("distance_map")
        spatial_keys.append("distance_map")
    base = [
        transforms.LoadImaged(keys=sample_keys, ensure_channel_first=True),
        transforms.Orientationd(keys=["image", "label"], axcodes="RAS"),
        transforms.Spacingd(
            keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")
        ),
        transforms.ScaleIntensityRanged(
            keys="image",
            a_min=float(intensity[0]),
            a_max=float(intensity[1]),
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ]
    if training:
        base.append(ValidateDistanceMapd(len(config["class_names"])))
    base.append(
        transforms.CropForegroundd(
            keys=spatial_keys, source_key="image", allow_smaller=True
        )
    )
    if training:
        base.extend(
            [
                transforms.RandCropByPosNegLabeld(
                    keys=spatial_keys,
                    label_key="label",
                    spatial_size=roi,
                    pos=1,
                    neg=1,
                    num_samples=1,
                    image_key="image",
                    image_threshold=0,
                    allow_smaller=True,
                ),
                transforms.SpatialPadd(keys=["image", "label"], spatial_size=roi),
                transforms.SpatialPadd(
                    keys="distance_map", spatial_size=roi, value=float("inf")
                ),
                transforms.RandFlipd(keys=spatial_keys, prob=0.2, spatial_axis=0),
                transforms.RandFlipd(keys=spatial_keys, prob=0.2, spatial_axis=1),
                transforms.RandFlipd(keys=spatial_keys, prob=0.2, spatial_axis=2),
                transforms.RandRotate90d(keys=spatial_keys, prob=0.2, max_k=3),
                transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.1),
                transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.1),
            ]
        )
    base.append(transforms.EnsureTyped(keys=sample_keys, track_meta=True))
    return transforms.Compose(base)
