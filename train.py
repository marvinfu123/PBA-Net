from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from pbanet.config import load_config
from pbanet.data import build_loader
from pbanet.dd_loss import dd_loss
from pbanet.engine import (
    build_model,
    initialize_distributed,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    train_epoch,
    validate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pbanet-train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--datalist", required=True)
    parser.add_argument("--split-manifest")
    parser.add_argument("--dd-alpha", required=True, type=float)
    parser.add_argument("--dd-sigma", required=True, type=float)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--resume")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training = config.training
    distributed, rank, _, device = initialize_distributed()
    set_seed(int(training.get("seed", 42)), rank)
    output_dir = Path(args.output_dir).expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    train_loader = build_loader(
        config.dataset,
        config.data,
        args.data_root,
        args.datalist,
        "training",
        args.fold,
        int(training["batch_size"]),
        int(training["workers"]),
        distributed,
        float(training.get("cache_rate", 0.0)),
        split_manifest=args.split_manifest,
    )
    validation_loader = build_loader(
        config.dataset,
        config.data,
        args.data_root,
        args.datalist,
        "validation",
        args.fold,
        1,
        int(training["workers"]),
        distributed,
        float(training.get("cache_rate", 0.0)),
        split_manifest=args.split_manifest,
    )
    model = build_model(config).to(device)
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[device.index], output_device=device.index
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(training["epochs"])
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(training.get("amp", True)) and device.type == "cuda"
    )
    loss_function = partial(
        dd_loss,
        alpha=args.dd_alpha,
        sigma=args.dd_sigma,
    )
    start_epoch = 0
    best_dice = float("-inf")
    if args.resume:
        checkpoint = load_checkpoint(model, args.resume, device)
        if checkpoint.get("fold") is not None and checkpoint["fold"] != args.fold:
            raise ValueError("The checkpoint belongs to a different fold")
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_dice = float(checkpoint.get("best_dice", best_dice))
    epochs = int(training["epochs"])
    validation_interval = int(training["validation_interval"])
    amp = bool(training.get("amp", True)) and device.type == "cuda"
    for epoch in range(start_epoch, epochs):
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        loss = train_epoch(
            model, train_loader, optimizer, loss_function, scaler, device, amp, rank
        )
        scheduler.step()
        if rank == 0:
            print(
                f"epoch={epoch + 1}/{epochs} loss={loss:.6f} lr={scheduler.get_last_lr()[0]:.8f}"
            )
        should_validate = (epoch + 1) % validation_interval == 0 or epoch + 1 == epochs
        if should_validate:
            dice = validate(model, validation_loader, config, device)
            if rank == 0:
                print(f"epoch={epoch + 1}/{epochs} validation_dice={dice:.6f}")
                if dice > best_dice:
                    best_dice = dice
                    save_checkpoint(
                        output_dir / "model_best.pt",
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        best_dice,
                        fold=args.fold,
                    )
    if rank == 0:
        save_checkpoint(
            output_dir / "model_final.pt",
            model,
            optimizer,
            scheduler,
            epochs - 1,
            best_dice,
            fold=args.fold,
        )
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
