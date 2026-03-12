# Speech Tech — HW1: Digital Signal Processing

Log Mel Filterbank extraction layer and binary speech classification (YES/NO) on Google Speech Commands.

## Structure

```
melbanks.py            — LogMelFilterBanks (torch.nn.Module)
train.py               — Training pipeline with n_mels / groups experiments
evaluate_melbanks.py   — Verification against torchaudio + comparison plot
plot_results.py        — Generate report plots from experiment JSONs
reports/HW1_REPORT.md   — Report for assignment 1
```

## Quick start

```bash
uv sync
uv run python evaluate_melbanks.py
uv run python train.py --run_all_experiments
uv run python plot_results.py
```

## Single experiment

```bash
uv run python train.py --n_mels 80 --groups 1 --epochs 20
```
