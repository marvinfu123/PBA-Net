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

## BTCV and KiMR-1K

Use a case index with a `cases` object keyed by case ID. A BTCV case entry uses `image`, `label`, and `distance_map`:

```json
{
  "cases": {
    "img0001": {
      "image": "imagesTr/img0001.nii.gz",
      "label": "labelsTr/label0001.nii.gz",
      "distance_map": "distance_maps/img0001.nii.gz"
    }
  }
}
```

A KiMR-1K case entry uses `image_a`, `image_c`, `image_v`, `label`, and `distance_map`. The input channel order is arterial, non-contrast, venous. Each patient has one case ID for all three phases.

Pass the case index with `--datalist` and the fold assignments with `--split-manifest`. Both may also be placed in one JSON document and passed with `--datalist`. For example, the fold assignment structure is:

```json
{
  "folds": [
    {
      "fold": 1,
      "train": ["example_train_case"],
      "validation": ["example_validation_case"],
      "test": ["example_test_case"]
    }
  ]
}
```

Use the fold numbers from the manifest with `--fold`. Every ID in a fold must resolve to a case, and the three lists must be disjoint. The paper's per-fold train/validation/test counts are 18/6/6 for BTCV and 1004/100/276 for KiMR-1K. Validation DSC selects the checkpoint, and the test split provides the final scores.

For both datasets, compute distance maps after RAS orientation and resampling to the configured spacing. BTCV uses 13 foreground channels and KiMR-1K uses one. Distance maps are required for cases used in training.
