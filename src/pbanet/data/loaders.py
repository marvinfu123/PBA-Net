from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from monai.data import CacheDataset, DataLoader, Dataset
from torch.utils.data import DistributedSampler

from . import brats21, btcv, kimr1k


TRANSFORM_BUILDERS = {
    "brats21": brats21.build_transforms,
    "btcv": btcv.build_transforms,
    "kimr1k": kimr1k.build_transforms,
}


def _resolve_value(value: Any, root: Path) -> Any:
    if isinstance(value, list):
        return [_resolve_value(item, root) for item in value]
    if isinstance(value, str):
        path = Path(value)
        return str(path if path.is_absolute() else root / path)
    return value


def _resolve_entries(entries: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    path_keys = {
        "image",
        "image_a",
        "image_c",
        "image_v",
        "label",
        "distance_map",
    }
    return [
        {
            key: _resolve_value(value, root) if key in path_keys else value
            for key, value in entry.items()
        }
        for entry in entries
    ]


def _select_entries(
    document: dict[str, Any], dataset: str, split: str, fold: int
) -> list[dict[str, Any]]:
    if dataset == "kimr1k":
        entries = list(document.get("training", []))
        if not entries or any("fold" not in entry for entry in entries):
            raise ValueError(
                "KiMR-1K requires a patient-level fold field in every training entry"
            )
        if split == "training":
            return [entry for entry in entries if int(entry["fold"]) != fold]
        return [entry for entry in entries if int(entry["fold"]) == fold]
    entries = document.get(split)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"The datalist does not contain a non-empty {split} section")
    return entries


def load_entries(
    dataset: str, data_root: str | Path, datalist: str | Path, split: str, fold: int
) -> list[dict[str, Any]]:
    root = Path(data_root).expanduser().resolve()
    manifest = Path(datalist).expanduser().resolve()
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError("The dataset manifest must be a JSON object")
    entries = _select_entries(document, dataset, split, fold)
    if split == "training":
        missing = [
            index for index, entry in enumerate(entries) if "distance_map" not in entry
        ]
        if missing:
            positions = ", ".join(str(index) for index in missing)
            raise ValueError(
                f"Training entries missing distance_map at indices: {positions}"
            )
    return _resolve_entries(entries, root)


def build_loader(
    dataset: str,
    data_config: dict[str, Any],
    data_root: str | Path,
    datalist: str | Path,
    split: str,
    fold: int,
    batch_size: int,
    workers: int,
    distributed: bool,
    cache_rate: float,
) -> DataLoader:
    if dataset not in TRANSFORM_BUILDERS:
        raise KeyError(f"Unsupported dataset: {dataset}")
    entries = load_entries(dataset, data_root, datalist, split, fold)
    transform = TRANSFORM_BUILDERS[dataset](data_config, split == "training")
    if cache_rate > 0:
        dataset_object = CacheDataset(
            entries, transform, cache_rate=cache_rate, num_workers=workers
        )
    else:
        dataset_object = Dataset(entries, transform)
    sampler = (
        DistributedSampler(dataset_object, shuffle=split == "training")
        if distributed
        else None
    )
    return DataLoader(
        dataset_object,
        batch_size=batch_size if split == "training" else 1,
        shuffle=split == "training" and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
