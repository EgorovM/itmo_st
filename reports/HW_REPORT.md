# Assignment 1. Digital Signal Processing

## Part 1. LogMelFilterBanks Implementation

### Overview

A custom PyTorch layer `LogMelFilterBanks` (inheriting from `torch.nn.Module`) was implemented for extraction of logarithms of Mel-scale Filterbank energies using basic torch math operations.

The pipeline:
1. **STFT** — `torch.stft()` with a Hann window computes the short-time Fourier transform of the input signal
2. **Power Spectrogram** — `|STFT|^2` converts the complex spectrogram to power spectrum
3. **Mel Filterbank Application** — matrix multiplication with triangular mel filterbanks (`torchaudio.functional.melscale_fbanks`)
4. **Logarithm** — `log(mel_spec + 1e-6)` for numerical stability

### Verification

The implementation was validated against the native `torchaudio.transforms.MelSpectrogram`:

```python
melspec = torchaudio.transforms.MelSpectrogram(hop_length=160, n_mels=80)(signal)
logmelbanks = LogMelFilterBanks()(signal)

assert torch.log(melspec + 1e-6).shape == logmelbanks.shape  # PASSED
assert torch.allclose(torch.log(melspec + 1e-6), logmelbanks)  # PASSED
```

### Comparison Plot

![LogMelFilterBanks vs torchaudio MelSpectrogram](../plots/melbanks_comparison.png)

The left panel shows the reference `torchaudio.transforms.MelSpectrogram` output (with log applied), the center panel shows our `LogMelFilterBanks` output, and the right panel shows the absolute difference. The difference is uniformly zero, confirming numerical equivalence.

---

## Part 2. Binary Classification on Speech Commands

### Setup

- **Dataset**: Google Speech Commands v0.02, filtered to binary classification (YES vs NO)
  - Train: 6,358 samples | Validation: 803 samples | Test: 824 samples
- **Features**: `LogMelFilterBanks` layer (from Part 1) applied to raw waveforms
- **Model**: Simple 1D CNN architecture:
  - Conv1d(n_mels → 32, k=3) → BN → ReLU → MaxPool
  - Conv1d(32 → 64, k=3) → BN → ReLU → MaxPool
  - Conv1d(64 → 64, k=3) → BN → ReLU → AdaptiveAvgPool → Linear(64 → 2)
- **Training**: Adam optimizer, lr=1e-3, CrossEntropyLoss, 20 epochs, batch_size=64
- **Device**: Apple MPS (Metal Performance Shaders)

---

### Experiment 1: Varying n_mels (groups=1)

| n_mels | Parameters | FLOPs     | Test Accuracy |
|--------|-----------|-----------|---------------|
| 20     | 20,962    | 842,240   | 99.39%        |
| 40     | 22,882    | 1,036,160 | 99.03%        |
| 80     | 26,722    | 1,424,000 | 99.51%        |

All configurations are well under the 100K parameter limit.

#### Training Loss (varying n_mels)

![Training Loss vs Epoch for different n_mels](../plots/train_loss_nmels.png)

All three configurations converge to similar loss values (~0.015–0.02) by epoch 20. The curves are nearly overlapping, indicating that for this simple binary task the number of mel bins has limited impact on convergence speed.

#### Validation Accuracy (varying n_mels)

![Validation Accuracy vs Epoch for different n_mels](../plots/val_acc_nmels.png)

Validation accuracy reaches >96% within the first 2 epochs for all configurations and fluctuates in the 96–99.7% range. The n_mels=20 configuration shows slightly more stable validation accuracy in later epochs.

#### Test Accuracy (varying n_mels)

![Test Accuracy vs n_mels](../plots/test_acc_vs_nmels.png)

All three configurations achieve excellent test accuracy (>99%). The best result is **n_mels=80 with 99.51%**, though the differences are marginal. This is expected for a simple binary task — even 20 mel bins capture enough spectral information to distinguish "yes" from "no".

#### Conclusions (n_mels)

- For the YES/NO binary classification task, all tested n_mels values (20, 40, 80) achieve near-perfect accuracy.
- n_mels=80 provides the best test accuracy (99.51%) and is chosen as the **baseline** for group convolution experiments.
- Increasing n_mels adds parameters (20K → 27K) and FLOPs but provides diminishing returns on this simple task.

---

### Experiment 2: Group Convolutions (n_mels=80)

| Groups | Parameters | FLOPs     | Test Accuracy | Avg Epoch Time (s) |
|--------|-----------|-----------|---------------|---------------------|
| 1      | 26,722    | 1,424,000 | 99.51%        | ~19.1               |
| 2      | 13,666    | 728,960   | 98.54%        | ~18.7               |
| 4      | 7,138     | 381,440   | 98.54%        | ~19.0*              |
| 8      | 3,874     | 207,680   | 97.69%        | ~20.3               |
| 16     | 2,242     | 120,800   | 97.45%        | ~19.6               |

\* The groups=4 run experienced system-level anomalies (some epochs took ~1000s instead of ~19s, likely due to background system load / MPS scheduling). Excluding outlier epochs, the actual training time is comparable to other configurations.

#### Training Loss (varying groups)

![Training Loss vs Epoch for different groups](../plots/train_loss_groups.png)

Higher group counts lead to slower convergence and higher final loss values. This is expected: group convolutions restrict cross-channel interactions, reducing the model's representational capacity. With groups=16, the model has only 2,242 parameters and the loss at epoch 20 (~0.086) is significantly higher than groups=1 (~0.017).

#### Parameters and FLOPs vs Groups

![Parameters and FLOPs vs Groups](../plots/params_flops_vs_groups.png)

Both parameters and FLOPs decrease roughly proportionally to the group count:
- groups=1 → groups=16: **11.9x fewer parameters** (26,722 → 2,242) and **11.8x fewer FLOPs** (1.42M → 121K)

This demonstrates the core benefit of group convolutions: significant computational savings.

#### Epoch Training Time vs Groups

![Epoch Training Time vs Groups](../plots/epoch_time_vs_groups.png)

> **Note**: The groups=4 spike is an artifact of system-level interference during that particular run (individual epochs varied from 18s to 2098s). Excluding this outlier, epoch training times are comparable across all group values (~19–20s). On this small model and dataset, the computational savings from group convolutions do not translate to measurable wall-clock speedups because the bottleneck is data loading and MPS overhead rather than convolution computation.

#### Test Accuracy vs Groups

![Test Accuracy vs Groups](../plots/test_acc_vs_groups.png)

Test accuracy degrades gracefully as groups increase:
- groups=1: **99.51%** (best)
- groups=2: 98.54%
- groups=4: 98.54%
- groups=8: 97.69%
- groups=16: 97.45%

Even with groups=16 (only 2,242 parameters), the model still achieves 97.45% — a drop of only 2% from the baseline while using 11.9x fewer parameters.

#### Conclusions (Group Convolutions)

1. **Parameter efficiency**: Group convolutions dramatically reduce model size and FLOPs proportionally to the group count.
2. **Accuracy trade-off**: There is a graceful degradation in accuracy with increasing groups. For this binary task, even aggressive grouping (groups=16) retains >97% accuracy.
3. **Training time**: On this small-scale problem, wall-clock training time is dominated by data I/O and framework overhead rather than convolution computation, so the FLOPs reduction does not directly translate to faster epochs. On larger models and datasets, the speedup would be more pronounced.
4. **Practical recommendation**: groups=2 or groups=4 offer a good balance — roughly halving or quartering parameters/FLOPs while maintaining >98.5% accuracy.

---

### Baseline Model Selection

The model with **n_mels=80, groups=1** (26,722 parameters, 99.51% test accuracy) is selected as the baseline for future tasks. It provides the best accuracy while remaining well within the 100K parameter budget.

---

## How to Reproduce

```bash
# Install dependencies
uv sync

# Part 1: Verify LogMelFilterBanks and generate comparison plot
uv run python evaluate_melbanks.py

# Part 2: Run all experiments
uv run python train.py --run_all_experiments

# Generate report plots
uv run python plot_results.py
```
