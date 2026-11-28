from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from monai.inferers import sliding_window_inference
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from .config import ExperimentConfig
from .metrics import validation_dice
from .modeling import PBANet


def set_seed(seed: int, rank: int = 0) -> None:
    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def initialize_distributed() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
        return True, dist.get_rank(), world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def build_model(config: ExperimentConfig) -> PBANet:
    values = config.model
    roi = tuple(config.data["roi_size"])
    return PBANet(
        img_size=roi,
        in_channels=int(values["in_channels"]),
        out_channels=int(values["out_channels"]),
        depths=tuple(values.get("depths", [2, 2, 2, 2])),
        num_heads=tuple(values.get("num_heads", [3, 6, 12, 24])),
        feature_size=int(values.get("feature_size", 48)),
        norm_name=values.get("norm_name", "instance"),
        drop_rate=float(values.get("drop_rate", 0.0)),
        attn_drop_rate=float(values.get("attn_drop_rate", 0.0)),
        dropout_path_rate=float(values.get("dropout_path_rate", 0.0)),
        use_checkpoint=bool(values.get("use_checkpoint", True)),
    )


def _model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return (
        model.module.state_dict()
        if isinstance(model, DistributedDataParallel)
        else model.state_dict()
    )


def load_checkpoint(
    model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device
) -> dict[str, Any]:
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser().resolve(), map_location=device
    )
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    target = model.module if isinstance(model, DistributedDataParallel) else model
    target.load_state_dict(normalized, strict=True)
    return checkpoint if isinstance(checkpoint, dict) else {}


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_dice: float,
    *,
    fold: int | None = None,
) -> None:
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "best_dice": best_dice,
            "fold": fold,
            "model": _model_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        temporary,
    )
    temporary.replace(destination)


def train_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_function,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    amp: bool,
    rank: int,
) -> float:
    model.train()
    total = torch.zeros(2, dtype=torch.float64, device=device)
    progress = tqdm(loader, dynamic_ncols=True, disable=rank != 0)
    for batch in progress:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        distance_map = batch["distance_map"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(image)
            loss = loss_function(logits, target, distance_map)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("dd_loss must return a scalar torch.Tensor")
        if not torch.isfinite(loss):
            raise FloatingPointError("dd_loss returned a non-finite value")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
        scaler.step(optimizer)
        scaler.update()
        total[0] += loss.detach().double()
        total[1] += 1
        if rank == 0:
            progress.set_postfix(loss=f"{loss.item():.5f}")
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return float((total[0] / total[1].clamp_min(1)).item())


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    config: ExperimentConfig,
    device: torch.device,
) -> float:
    model.eval()
    inference = config.inference
    data = config.data
    model_config = config.model
    total = torch.zeros(2, dtype=torch.float64, device=device)
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        logits = sliding_window_inference(
            image,
            roi_size=tuple(data["roi_size"]),
            sw_batch_size=int(inference["sw_batch_size"]),
            predictor=model,
            overlap=float(inference["overlap"]),
        )
        score = validation_dice(
            logits, target, config.dataset, int(model_config["out_channels"])
        )
        total[0] += score.double()
        total[1] += 1
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return float((total[0] / total[1].clamp_min(1)).item())
