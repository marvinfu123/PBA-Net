from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from pbanet.config import load_config
from pbanet.data import build_loader
from pbanet.engine import build_model, load_checkpoint, set_seed
from pbanet.metrics import binary_metrics, discrete_channels, summarize_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pbanet-evaluate")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--datalist", required=True)
    parser.add_argument("--split-manifest")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--split", choices=("validation", "test"))
    return parser.parse_args()


def _case_id(batch: dict, index: int) -> str:
    value = batch.get("id")
    if isinstance(value, (list, tuple)) and value:
        return str(value[0])
    if isinstance(value, str):
        return value
    metadata = batch.get("image_meta_dict", {})
    filenames = metadata.get("filename_or_obj") if isinstance(metadata, dict) else None
    if isinstance(filenames, (list, tuple)) and filenames:
        return Path(str(filenames[0])).name.replace(".nii.gz", "").replace(".nii", "")
    return f"case_{index:04d}"


def _spacing(batch: dict, configured_spacing) -> tuple[float, float, float]:
    if configured_spacing:
        return tuple(float(value) for value in configured_spacing)
    label = batch["label"]
    affine = getattr(label, "affine", None)
    if affine is None:
        return 1.0, 1.0, 1.0
    matrix = (
        affine[0].detach().cpu().numpy()
        if affine.ndim == 3
        else affine.detach().cpu().numpy()
    )
    values = np.sqrt(np.sum(np.square(matrix[:3, :3]), axis=0))
    return tuple(float(value) for value in values)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config.training.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = args.split or str(config.data["evaluation_split"])
    loader = build_loader(
        config.dataset,
        config.data,
        args.data_root,
        args.datalist,
        split,
        args.fold,
        1,
        int(config.training["workers"]),
        False,
        0.0,
        split_manifest=args.split_manifest,
    )
    model = build_model(config).to(device)
    checkpoint = load_checkpoint(model, args.checkpoint, device)
    if checkpoint.get("fold") is not None and checkpoint["fold"] != args.fold:
        raise ValueError("The checkpoint belongs to a different fold")
    model.eval()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(config.data["class_names"])
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            image = batch["image"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            logits = sliding_window_inference(
                image,
                roi_size=tuple(config.data["roi_size"]),
                sw_batch_size=int(config.inference["sw_batch_size"]),
                predictor=model,
                overlap=float(config.inference["overlap"]),
            )
            predictions, references = discrete_channels(
                logits,
                target,
                config.dataset,
                int(config.model["out_channels"]),
            )
            spacing = _spacing(batch, config.data.get("spacing"))
            case = _case_id(batch, index)
            for class_name, prediction, reference in zip(
                class_names, predictions, references, strict=True
            ):
                try:
                    result = binary_metrics(
                        prediction,
                        reference,
                        spacing,
                        float(config.inference["surface_tolerance_mm"]),
                    )
                except ValueError as error:
                    raise ValueError(f"Case {case}, class {class_name}: {error}") from error
                rows.append({"case": case, "class": class_name, **result})
    summary = summarize_metrics(rows, class_names)
    summary_json = json.dumps(summary, indent=2, allow_nan=False)
    with (output_dir / "metrics_per_case.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["case", "class", "dice", "hd95", "nsd", "masd"]
        )
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics_summary.json").write_text(
        summary_json, encoding="utf-8"
    )
    print(summary_json)


if __name__ == "__main__":
    main()
