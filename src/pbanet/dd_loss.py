from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _prepare_channels(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim < 4:
        raise ValueError("logits must include batch, channel, and spatial dimensions")
    if target.ndim == logits.ndim - 1:
        target = target.unsqueeze(1)
    if target.ndim != logits.ndim:
        raise ValueError("target and logits must have the same number of dimensions")
    if target.shape[0] != logits.shape[0] or target.shape[2:] != logits.shape[2:]:
        raise ValueError(
            "target and logits must have matching batch and spatial shapes"
        )
    logits_float = logits.float()
    channels = logits.shape[1]
    if channels > 1 and target.shape[1] == 1:
        raw_labels = target[:, 0]
        if torch.any(raw_labels != raw_labels.round()):
            raise ValueError("categorical targets must contain integer class indices")
        labels = raw_labels.long()
        if torch.any(labels < 0) or torch.any(labels >= channels):
            raise ValueError("target contains a class index outside the logits range")
        target_channels = F.one_hot(labels, num_classes=channels).movedim(-1, 1)
        probabilities = torch.softmax(logits_float, dim=1)
        return probabilities[:, 1:], target_channels[:, 1:].to(probabilities.dtype)
    if target.shape[1] != channels:
        raise ValueError("multilabel targets must have the same channels as logits")
    probabilities = torch.sigmoid(logits_float)
    target_channels = target.to(dtype=probabilities.dtype)
    if torch.any(target_channels < 0) or torch.any(target_channels > 1):
        raise ValueError("multilabel targets must be within [0, 1]")
    return probabilities, target_channels


def _distance_weights(
    distance_map: torch.Tensor,
    reference: torch.Tensor,
    alpha: float,
    sigma: float,
) -> torch.Tensor:
    if distance_map.ndim == reference.ndim - 1:
        distance_map = distance_map.unsqueeze(1)
    if distance_map.shape != reference.shape:
        raise ValueError("distance_map must match the prepared foreground target shape")
    distances = distance_map.to(device=reference.device, dtype=reference.dtype)
    if torch.isnan(distances).any() or torch.any(distances < 0):
        raise ValueError("distance_map must contain non-negative distances")
    return 1.0 + alpha * torch.exp(-(distances.square()) / (2.0 * sigma**2))


def dd_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    distance_map: torch.Tensor,
    alpha: float,
    sigma: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    probabilities, target_channels = _prepare_channels(logits, target)
    weights = _distance_weights(
        distance_map,
        target_channels,
        alpha,
        sigma,
    )
    spatial_axes = tuple(range(2, probabilities.ndim))
    intersection = torch.sum(
        weights * probabilities * target_channels,
        dim=spatial_axes,
    )
    denominator = torch.sum(
        weights * (probabilities + target_channels),
        dim=spatial_axes,
    )
    return (1.0 - 2.0 * intersection / (denominator + epsilon)).mean()
