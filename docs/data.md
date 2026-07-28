# Data organization

The repository does not distribute medical images, precomputed distance maps, or KiMR-1K subject metadata. Dataset locations are supplied at runtime with `--data-root`, and split manifests are supplied with `--datalist`.

All manifest paths are relative to the selected data root. Absolute paths are also accepted but are not recommended for shared manifests.

Each training entry includes a `distance_map` NIfTI file containing the case-level Euclidean distance transform used by DD Loss. The distance maps are computed once on the deterministic preprocessing grid and are not recomputed from sampled training patches. Random cropping, flipping, and right-angle rotation are applied jointly to images, labels, and distance maps.

Distance-map channels follow the foreground class order listed in the corresponding configuration. The NIfTI array may contain a single 3D channel or multiple channels on its final axis, and its affine must match the deterministically preprocessed label. Values must be non-negative, and an absent class is represented by an infinite-distance channel. EDT values and `--dd-sigma` use the same distance unit.

## BraTS21

BraTS21 uses explicit `training`, `validation`, and `test` sections. Each image list follows the channel order FLAIR, T1ce, T1, T2.

```json
{
  "training": [
    {
      "id": "case_identifier",
      "image": ["flair.nii.gz", "t1ce.nii.gz", "t1.nii.gz", "t2.nii.gz"],
      "label": "seg.nii.gz",
      "distance_map": "distance_maps/case_identifier.nii.gz"
    }
  ],
  "validation": [],
  "test": []
}
```

The expected partition is 80% training, 15% validation, and 5% testing. BraTS21 distance maps use the native image grid and the channel order TC, WT, ET. Validation and test entries do not require `distance_map`.

## BTCV

BTCV uses the Medical Segmentation Decathlon-style `training` and `validation` sections.

```json
{
  "training": [
    {
      "image": "imagesTr/img0001.nii.gz",
      "label": "labelsTr/label0001.nii.gz",
      "distance_map": "distance_maps/img0001.nii.gz"
    }
  ],
  "validation": [
    {
      "image": "imagesTr/img0025.nii.gz",
      "label": "labelsTr/label0025.nii.gz"
    }
  ]
}
```

The expected partition contains 24 training cases and 6 validation cases. BTCV distance maps are generated after RAS orientation and resampling to the configured spacing. They contain 13 channels in configuration order and exclude the background. Validation entries do not require `distance_map`.

## KiMR-1K

KiMR-1K uses patient-level five-fold cross-validation. Every entry contains its predefined fold and the five relative file paths.

```json
{
  "training": [
    {
      "id": "anonymous_case_identifier",
      "fold": 0,
      "image_a": "arterial.nii.gz",
      "image_c": "non_contrast.nii.gz",
      "image_v": "venous.nii.gz",
      "label": "mask.nii.gz",
      "distance_map": "distance_map.nii.gz"
    }
  ]
}
```

For a selected fold, the remaining four folds are used for training and the selected fold is used exclusively for evaluation. Because every case can enter a training partition, every entry includes a one-channel distance map generated after RAS orientation and resampling to the configured spacing. The channel order of the input images is arterial, non-contrast, venous. The private KiMR-1K manifest is intentionally excluded from this repository.
