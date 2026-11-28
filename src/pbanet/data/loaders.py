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


def _select_fold_entries(
    document: dict[str, Any], split_document: dict[str, Any], split: str, fold: int | None
) -> list[dict[str, Any]]:
    cases = document.get("cases")
    folds = split_document.get("folds")
    if not isinstance(cases, dict) or not isinstance(folds, list):
        raise ValueError("Cross-validation requires a cases object and a folds list")
    if fold is None:
        raise ValueError("Specify --fold for BTCV or KiMR-1K")
    matches = [entry for entry in folds if isinstance(entry, dict) and entry.get("fold") == fold]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one definition for fold {fold}")
    assignments = matches[0]
    roles = {"training": "train", "validation": "validation", "test": "test"}
    seen = set()
    for role in roles.values():
        ids = assignments.get(role)
        if not isinstance(ids, list) or not ids or any(not isinstance(case_id, str) for case_id in ids):
            raise ValueError(f"Fold {fold} requires a non-empty {role} list of case IDs")
        for case_id in ids:
            if case_id in seen:
                raise ValueError(f"Repeated case {case_id} in fold {fold}")
            if not isinstance(cases.get(case_id), dict):
                raise ValueError(f"Case {case_id} in fold {fold} has no entry in cases")
            seen.add(case_id)
    return [{**cases[case_id], "id": case_id} for case_id in assignments[roles[split]]]


def _read_manifest(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"The dataset manifest must be a JSON object: {path}")
    return document


def _select_entries(document: dict[str, Any], split: str) -> list[dict[str, Any]]:
    entries = document.get(split)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"The datalist does not contain a non-empty {split} section")
    return entries


def load_entries(
    dataset: str,
    data_root: str | Path,
    datalist: str | Path,
    split: str,
    fold: int | None,
    split_manifest: str | Path | None = None,
) -> list[dict[str, Any]]:
    root = Path(data_root).expanduser().resolve()
    document = _read_manifest(datalist)
    if dataset in {"btcv", "kimr1k"}:
        splits = _read_manifest(split_manifest) if split_manifest else document
        entries = _select_fold_entries(document, splits, split, fold)
    else:
        entries = _select_entries(document, split)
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
    fold: int | None,
    batch_size: int,
    workers: int,
    distributed: bool,
    cache_rate: float,
    split_manifest: str | Path | None = None,
) -> DataLoader:
    if dataset not in TRANSFORM_BUILDERS:
        raise KeyError(f"Unsupported dataset: {dataset}")
    entries = load_entries(dataset, data_root, datalist, split, fold, split_manifest)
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
