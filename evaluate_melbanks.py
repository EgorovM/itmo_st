"""
Part 1 Evaluation: Compare LogMelFilterBanks vs torchaudio.transforms.MelSpectrogram.
Downloads a sample audio file from Speech Commands, runs both implementations,
asserts correctness, and saves comparison plots.
"""

import torch
import torchaudio
import matplotlib.pyplot as plt
import os

from melbanks import LogMelFilterBanks


def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    dataset = torchaudio.datasets.SPEECHCOMMANDS("./data", download=True, subset="testing")
    waveform, sr, *_ = dataset[0]
    assert sr == 16000, f"Expected 16kHz, got {sr}"

    print(f"Loaded audio: shape={waveform.shape}, sr={sr}")

    melspec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=400,
        hop_length=160,
        n_mels=80,
    )
    melspec = melspec_transform(waveform)
    ref_logmel = torch.log(melspec + 1e-6)

    logmelbanks_layer = LogMelFilterBanks()
    our_logmel = logmelbanks_layer(waveform)

    print(f"Reference shape: {ref_logmel.shape}")
    print(f"Our shape:       {our_logmel.shape}")
    assert ref_logmel.shape == our_logmel.shape, (
        f"Shape mismatch: {ref_logmel.shape} vs {our_logmel.shape}"
    )
    assert torch.allclose(ref_logmel, our_logmel), "Values do not match!"
    print("Assertion passed: shapes and values match.")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    im0 = axes[0].imshow(
        ref_logmel.squeeze(0).numpy(), aspect="auto", origin="lower", cmap="viridis"
    )
    axes[0].set_title("torchaudio MelSpectrogram (log)")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Mel bin")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(
        our_logmel.squeeze(0).detach().numpy(), aspect="auto", origin="lower", cmap="viridis"
    )
    axes[1].set_title("LogMelFilterBanks (ours)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Mel bin")
    plt.colorbar(im1, ax=axes[1])

    diff = (ref_logmel - our_logmel).abs().squeeze(0).detach().numpy()
    im2 = axes[2].imshow(diff, aspect="auto", origin="lower", cmap="hot")
    axes[2].set_title("Absolute Difference")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Mel bin")
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    plt.savefig("plots/melbanks_comparison.png", dpi=150)
    plt.close()
    print("Saved plots/melbanks_comparison.png")


if __name__ == "__main__":
    main()
