from __future__ import annotations

from typing import Any

from monai import transforms

from .distance import ValidateDistanceMapd


def build_transforms(config: dict[str, Any], training: bool):
    image_keys = ["image_a", "image_c", "image_v"]
    load_keys = image_keys + ["label"]
    spatial_keys = list(load_keys)
    output_keys = ["image", "label"]
    if training:
        load_keys.append("distance_map")
        spatial_keys.append("distance_map")
        output_keys.append("distance_map")
    roi = tuple(config["roi_size"])
    spacing = tuple(config["spacing"])
    intensity = config["intensity"]
    pipeline = [
        transforms.LoadImaged(keys=load_keys, ensure_channel_first=True),
        transforms.Orientationd(keys=image_keys + ["label"], axcodes="RAS"),
        transforms.Spacingd(
            keys=image_keys + ["label"],
            pixdim=spacing,
            mode=("bilinear", "bilinear", "bilinear", "nearest"),
        ),
        transforms.ScaleIntensityRanged(
            keys=image_keys,
            a_min=float(intensity[0]),
            a_max=float(intensity[1]),
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ]
    if training:
        pipeline.append(ValidateDistanceMapd(len(config["class_names"])))
    pipeline.extend(
        [
            transforms.CropForegroundd(
                keys=spatial_keys,
                source_key="image_a",
                allow_smaller=True,
            ),
            transforms.ConcatItemsd(keys=image_keys, name="image"),
            transforms.DeleteItemsd(keys=image_keys),
        ]
    )
    if training:
        pipeline.extend(
            [
                transforms.SpatialPadd(keys=["image", "label"], spatial_size=roi),
                transforms.SpatialPadd(
                    keys="distance_map", spatial_size=roi, value=float("inf")
                ),
                transforms.RandSpatialCropd(
                    keys=output_keys, roi_size=roi, random_size=False
                ),
                transforms.RandFlipd(keys=output_keys, prob=0.2, spatial_axis=0),
                transforms.RandFlipd(keys=output_keys, prob=0.2, spatial_axis=1),
                transforms.RandFlipd(keys=output_keys, prob=0.2, spatial_axis=2),
                transforms.RandRotate90d(keys=output_keys, prob=0.2, max_k=3),
                transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.1),
                transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.1),
            ]
        )
    else:
        pipeline.append(
            transforms.SpatialPadd(keys=["image", "label"], spatial_size=roi)
        )
    pipeline.append(transforms.EnsureTyped(keys=output_keys, track_meta=True))
    return transforms.Compose(pipeline)
