from __future__ import annotations

import torch
import torchaudio


def build_mel_transform(sample_rate: int, n_mels: int = 80) -> torch.nn.Module:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=400,
        hop_length=160,
        n_mels=n_mels,
        f_min=0.0,
        f_max=8000.0,
        power=2.0,
    )


def build_resampler(orig_sr: int, target_sr: int) -> torch.nn.Module | None:
    if orig_sr == target_sr:
        return None
    return torchaudio.transforms.Resample(orig_sr, target_sr)


def waveform_to_log_mel(
    waveform: torch.Tensor,
    sample_rate: int,
    target_sr: int,
    mel_transform: torch.nn.Module,
    resampler: torch.nn.Module | None,
) -> torch.Tensor:
    """waveform (1, T) -> log-mel (1, n_mels, T')."""
    if resampler is not None:
        waveform = resampler(waveform)
        sample_rate = target_sr
    mel = mel_transform(waveform)
    mel = torch.clamp(mel, min=1e-10)
    return torch.log(mel)
