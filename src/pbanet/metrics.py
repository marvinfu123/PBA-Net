from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy import ndimage


def validation_dice(
    logits: torch.Tensor, target: torch.Tensor, dataset: str, out_channels: int
) -> torch.Tensor:
    if dataset == "btcv":
        prediction = torch.argmax(logits, dim=1)
        reference = target[:, 0].long()
        prediction_channels = torch.stack(
            [(prediction == index) for index in range(1, out_channels)], dim=1
        )
        reference_channels = torch.stack(
            [(reference == index) for index in range(1, out_channels)], dim=1
        )
    else:
        prediction_channels = torch.sigmoid(logits) >= 0.5
        reference_channels = target >= 0.5
    prediction_channels = prediction_channels.float()
    reference_channels = reference_channels.float()
    axes = tuple(range(2, prediction_channels.ndim))
    intersection = torch.sum(prediction_channels * reference_channels, dim=axes)
    denominator = torch.sum(prediction_channels, dim=axes) + torch.sum(
        reference_channels, dim=axes
    )
    return torch.where(
        denominator > 0, 2.0 * intersection / denominator, torch.ones_like(denominator)
    ).mean()


def discrete_channels(
    logits: torch.Tensor, target: torch.Tensor, dataset: str, out_channels: int
):
    if dataset == "btcv":
        prediction = torch.argmax(logits, dim=1)[0].detach().cpu().numpy()
        reference = target[0, 0].detach().cpu().numpy()
        predictions = [(prediction == index) for index in range(1, out_channels)]
        references = [(reference == index) for index in range(1, out_channels)]
        return predictions, references
    prediction = (torch.sigmoid(logits)[0] >= 0.5).detach().cpu().numpy()
    reference = (target[0] >= 0.5).detach().cpu().numpy()
    return [prediction[index] for index in range(prediction.shape[0])], [
        reference[index] for index in range(reference.shape[0])
    ]


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    return np.logical_xor(
        mask, ndimage.binary_erosion(mask, structure=structure, border_value=0)
    )


def binary_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing: tuple[float, float, float],
    tolerance: float,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    prediction_count = int(prediction.sum())
    reference_count = int(reference.sum())
    if prediction_count == 0 and reference_count == 0:
        return {"dice": 1.0, "hd95": 0.0, "nsd": 1.0, "masd": 0.0}
    if prediction_count == 0 or reference_count == 0:
        empty_mask = "prediction" if prediction_count == 0 else "reference"
        raise ValueError(f"HD95 and MASD require two surfaces; the {empty_mask} is empty")
    dice = (
        2.0
        * float(np.logical_and(prediction, reference).sum())
        / float(prediction_count + reference_count)
    )
    prediction_surface = _surface(prediction)
    reference_surface = _surface(reference)
    distance_to_reference = ndimage.distance_transform_edt(
        ~reference_surface, sampling=spacing
    )
    distance_to_prediction = ndimage.distance_transform_edt(
        ~prediction_surface, sampling=spacing
    )
    prediction_distances = distance_to_reference[prediction_surface]
    reference_distances = distance_to_prediction[reference_surface]
    hd95 = max(
        float(np.percentile(prediction_distances, 95)),
        float(np.percentile(reference_distances, 95)),
    )
    nsd = float(
        (
            np.count_nonzero(prediction_distances <= tolerance)
            + np.count_nonzero(reference_distances <= tolerance)
        )
        / (prediction_distances.size + reference_distances.size)
    )
    masd = 0.5 * (
        float(prediction_distances.mean()) + float(reference_distances.mean())
    )
    return {"dice": dice, "hd95": hd95, "nsd": nsd, "masd": masd}


def summarize_metrics(
    rows: list[dict[str, Any]], class_names: list[str]
) -> dict[str, Any]:
    summary: dict[str, Any] = {"classes": {}, "mean": {}}
    for class_name in class_names:
        class_rows = [row for row in rows if row["class"] == class_name]
        summary["classes"][class_name] = {
            metric: float(np.mean([row[metric] for row in class_rows]))
            for metric in ("dice", "hd95", "nsd", "masd")
        }
    summary["mean"] = {
        metric: float(
            np.mean([summary["classes"][name][metric] for name in class_names])
        )
        for metric in ("dice", "hd95", "nsd", "masd")
    }
    return summary
