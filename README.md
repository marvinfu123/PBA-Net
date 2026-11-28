# PBA-Net

Anonymous review repository for **PBA-Net: Robust 3D Medical Image Segmentation via a Progressive Boundary-Aware Network**.

PBA-Net provides a unified 3D segmentation pipeline for BTCV, BraTS21, and KiMR-1K. The release uses one shared network implementation, dataset-specific preprocessing modules, a common distributed training engine, and a common surface-aware evaluation pipeline.

## Included components

- A single `PBANet` implementation shared by all experiments
- Paper-aligned HFE hierarchy and Layer-0 EAGM interface
- Dataset pipelines for BTCV, BraTS21, and KiMR-1K
- Case-level precomputed EDT integration for DD Loss
- Eight-GPU distributed training through `torchrun`
- Sliding-window inference with 50% overlap
- DSC, HD95, NSD, and MASD evaluation
- Paper-aligned experiment configurations
- Built-in Distance-Weighted Dice Loss

## Repository structure

```text
PBA-NET-release/
  configs/
    brats21.yaml
    btcv.yaml
    kimr1k.yaml
  docs/
    data.md
  src/pbanet/
    data/
      brats21.py
      btcv.py
      distance.py
      kimr1k.py
      loaders.py
    modeling/
      attention.py
      decoder.py
      edge_guidance.py
      encoder.py
      hfe.py
      patch.py
      pbanet.py
      transformer.py
    config.py
    dd_loss.py
    engine.py
    metrics.py
  train.py
  evaluate.py
  requirements.txt
  pyproject.toml
```

## Installation

```bash
conda create -n pbanet python=3.10 -y
conda activate pbanet
pip install -r requirements.txt
pip install -e .
```

The manuscript experiments use PyTorch 2.4.1 and MONAI 1.3.2.

## Data preparation

Prepare a dataset root, case-level EDT files, and a JSON split manifest following [docs/data.md](docs/data.md). Medical images, distance maps, model checkpoints, generated predictions, logs, and private KiMR-1K metadata are intentionally kept outside the repository.

## DD Loss

The built-in `dd_loss` follows the manuscript formulation using class-wise Euclidean distance transforms and Gaussian boundary weighting. EDT files are precomputed per case on the deterministic preprocessing grid and supplied through each training manifest. Training patches reuse the aligned distance values after the same spatial transforms as their labels, avoiding repeated CPU EDT computation and preserving distances to boundaries outside a sampled patch. BTCV uses softmax probabilities with one-hot targets and excludes the background channel. BraTS21 and KiMR-1K use sigmoid probabilities and retain all output channels. 

## Training

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/brats21.yaml \
  --data-root "$BRATS21_ROOT" \
  --datalist "$BRATS21_DATALIST" \
  --dd-alpha "$PBA_DD_ALPHA" \
  --dd-sigma "$PBA_DD_SIGMA" \
  --output-dir runs/brats21
```

For BTCV and KiMR-1K, run training with the dataset configuration and the fold number from the split manifest. For example, for BTCV:

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/btcv.yaml \
  --data-root "$BTCV_ROOT" \
  --datalist "$BTCV_CASES" \
  --split-manifest "$BTCV_SPLITS" --fold 1 \
  --dd-alpha "$PBA_DD_ALPHA" --dd-sigma "$PBA_DD_SIGMA" \
  --output-dir runs/btcv/fold1
```

The training script selects `model_best.pt` by validation DSC.

## Evaluation

```bash
python evaluate.py \
  --config configs/brats21.yaml \
  --data-root "$BRATS21_ROOT" \
  --datalist "$BRATS21_DATALIST" \
  --checkpoint runs/brats21/model_best.pt \
  --output-dir outputs/brats21
```

Evaluation writes `metrics_per_case.csv` and `metrics_summary.json` to the selected output directory. NSD uses a surface tolerance of 1.0 mm.

For BTCV and KiMR-1K, reuse the training run's case index, split manifest and fold number, and evaluate its selected checkpoint on the test split. For example:

```bash
python evaluate.py --config configs/btcv.yaml \
  --data-root "$BTCV_ROOT" --datalist "$BTCV_CASES" \
  --split-manifest "$BTCV_SPLITS" --fold 1 --split test \
  --checkpoint runs/btcv/fold1/model_best.pt \
  --output-dir outputs/btcv/fold1
```

If exactly one mask is empty, evaluation reports the case and class and stops because HD95 and MASD require two surfaces.

## Dataset settings

| Dataset | Input | Target | ROI | Spacing |
| --- | --- | --- | --- | --- |
| BTCV | Abdominal CT | 13 organs | 96 × 96 × 96 | 1.5 × 1.5 × 2.0 mm³ |
| BraTS21 | FLAIR, T1ce, T1, T2 MRI | TC, WT, ET | 128 × 128 × 128 | Native |
| KiMR-1K | Arterial, non-contrast, venous CT | Kidney tumor | 192 × 192 × 32 | 1.5 × 1.5 × 2.0 mm³ |

## Review status

This repository is prepared for anonymous peer review. Author information, private clinical metadata, model checkpoints, and generated experiment artifacts are not included.
