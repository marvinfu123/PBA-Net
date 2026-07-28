from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    values: dict[str, Any]

    @property
    def dataset(self) -> str:
        return str(self.values["dataset"])

    @property
    def model(self) -> dict[str, Any]:
        return dict(self.values["model"])

    @property
    def training(self) -> dict[str, Any]:
        return dict(self.values["training"])

    @property
    def inference(self) -> dict[str, Any]:
        return dict(self.values["inference"])

    @property
    def data(self) -> dict[str, Any]:
        return dict(self.values["data"])


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("The experiment configuration must be a mapping")
    required = {"dataset", "model", "training", "inference", "data"}
    missing = sorted(required.difference(values))
    if missing:
        raise KeyError(f"Missing configuration sections: {', '.join(missing)}")
    return ExperimentConfig(values)
