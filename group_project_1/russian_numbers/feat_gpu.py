from __future__ import annotations

import random

import torch
import torch.nn as nn
from russian_numbers.audio import build_mel_transform


def utterance_cmvn_log_mel(x: torch.Tensor) -> torch.Tensor:
    """(F, T) or (1, F, T): normalize each mel bin over time (same as LogMelGpu path)."""
    if x.dim() == 3:
        x2 = x.squeeze(0)
        m = x2.mean(dim=-1, keepdim=True)
        s = x2.std(dim=-1, keepdim=True).clamp(min=1e-5)
        return ((x2 - m) / s).unsqueeze(0)
    m = x.mean(dim=-1, keepdim=True)
    s = x.std(dim=-1, keepdim=True).clamp(min=1e-5)
    return (x - m) / s


def wav_lengths_to_mel_lengths(
    wav_lens: torch.Tensor,
    hop_length: int = 160,
    extra_mel_frames: int = 1,
) -> torch.Tensor:
    """
    Map waveform sample counts to mel time frames for ``MelSpectrogram(n_fft=400, hop=160)``.

    The closed form ``wav // hop + 1`` matches torchaudio for full clips, but the **last
    digit** often sits in the final hop; Conformer/CTC then sees one fewer usable frame than
    needed and tends to confuse the tail (e.g. ``…9`` → ``…0``). **extra_mel_frames**
    (default **1**) extends the valid tail; still **clamp** to real ``mel.size(-1)`` at call
    sites. Set ``extra_mel_frames=0`` to restore the old strict count (e.g. ablations).
    """
    return (wav_lens // hop_length + 1 + int(extra_mel_frames)).clamp(min=1)


@torch.no_grad()
def apply_pitch_shift_gpu(
    wavs: torch.Tensor,
    wav_lens: torch.Tensor,
    *,
    sample_rate: int,
    p: float,
    semitones_max: int,
    n_fft: int,
    training: bool,
) -> torch.Tensor:
    """
    Random semitone shift per clip on the same device as ``wavs`` (CUDA supported).
    ``wavs`` is ``(B, 1, T)`` or ``(B, T)`` float32; ``wav_lens`` is ``(B,)`` valid samples per row.
    """
    if not training or p <= 0 or semitones_max <= 0:
        return wavs
    import torchaudio.functional as ta_f

    had_ch = wavs.dim() == 3
    w = wavs if had_ch else wavs.unsqueeze(1)
    if w.size(1) != 1:
        raise ValueError("apply_pitch_shift_gpu expects mono (channel=1).")
    b, _, t_pad = w.shape
    device = w.device
    apply_mask = torch.rand(b, device=device) < p
    if not bool(apply_mask.any().item()):
        return wavs
    choices = [
        i for i in range(-int(semitones_max), int(semitones_max) + 1) if i != 0
    ]
    if not choices:
        return wavs
    choice_t = torch.tensor(choices, device=device, dtype=torch.long)
    n_fft_i = max(128, int(n_fft))
    out = w.clone()
    for b_idx in apply_mask.nonzero(as_tuple=False).squeeze(1).tolist():
        t = int(wav_lens[b_idx].item())
        if t < n_fft_i * 2:
            continue
        pick = int(torch.randint(len(choice_t), (1,), device=device).item())
        n_steps = int(choice_t[pick].item())
        seg = out[b_idx, 0, :t].unsqueeze(0)  # (1, t) mono
        try:
            shifted = ta_f.pitch_shift(
                seg, sample_rate, n_steps=n_steps, n_fft=n_fft_i
            )
        except Exception:
            continue
        shifted = shifted.clamp(-1.0, 1.0)
        if shifted.dim() == 1:
            shifted = shifted.unsqueeze(0)
        tt = min(t, shifted.size(-1))
        out[b_idx, 0, :tt] = shifted[0, :tt]
        if tt < t:
            out[b_idx, 0, tt:t] = 0.0
    return out if had_ch else out.squeeze(1)


class LogMelGpu(nn.Module):
    """Batched log-mel on device (float32); SpecAugment when ``.train()`` mode."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mels: int = 80,
        freq_mask: int = 16,
        time_mask: int = 50,
        mel_noise_std: float = 0.02,
        mel_noise_p: float = 0.35,
        spec_mask_passes: int = 1,
        utterance_cmvn: bool = False,
    ):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.mel_noise_std = mel_noise_std
        self.mel_noise_p = mel_noise_p
        self.spec_mask_passes = max(1, int(spec_mask_passes))
        self.utterance_cmvn = bool(utterance_cmvn)
        self.mel = build_mel_transform(sample_rate, n_mels)

    def encode_log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Log-mel (+ optional utterance CMVN), **no** SpecAugment. Use when inserting
        extra steps (e.g. saliency masking) before ``spec_augment_training``.
        """
        if wav.dim() == 3 and wav.size(1) == 1:
            wav = wav.squeeze(1)
        mel = self.mel(wav)
        mel = torch.clamp(mel, min=1e-10)
        x = torch.log(mel)
        if self.utterance_cmvn:
            x = self._utterance_time_normalize(x)
        return x

    def spec_augment_training(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment / mel noise only when ``self.training``."""
        if self.training:
            return self._spec_augment_batch(x)
        return x

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: (B, 1, T) or (B, T) float32 on same device as self.mel
        returns log-mel (B, n_mels, T')
        """
        x = self.encode_log_mel(wav)
        return self.spec_augment_training(x)

    def _utterance_time_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Batched (B, F, T): per-sample CMVN over time."""
        m = x.mean(dim=-1, keepdim=True)
        s = x.std(dim=-1, keepdim=True).clamp(min=1e-5)
        return (x - m) / s

    def _spec_augment_batch(self, x: torch.Tensor) -> torch.Tensor:
        b, f_dim, t_dim = x.shape
        out = x.clone()
        for i in range(b):
            xi = out[i : i + 1]
            for _ in range(self.spec_mask_passes):
                if self.freq_mask > 0 and random.random() < 0.5:
                    ff = random.randint(1, self.freq_mask)
                    f0 = random.randint(0, max(0, f_dim - ff))
                    xi[:, f0 : f0 + ff, :] = 0
                if self.time_mask > 0 and random.random() < 0.5:
                    tt = random.randint(1, self.time_mask)
                    if t_dim > tt:
                        t0 = random.randint(0, t_dim - tt)
                        xi[:, :, t0 : t0 + tt] = 0
            if self.mel_noise_std > 0 and random.random() < self.mel_noise_p:
                xi = xi + torch.randn_like(xi, device=x.device, dtype=x.dtype) * self.mel_noise_std
            out[i : i + 1] = xi
        return out


def pad_wave_batch(
    waves: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """waves: list of (1, T) -> (B, 1, T_max), (B,) lengths."""
    lens = torch.tensor([w.size(1) for w in waves], dtype=torch.long)
    t_max = int(lens.max().item())
    b = len(waves)
    padded = torch.zeros(b, 1, t_max, dtype=waves[0].dtype)
    for i, w in enumerate(waves):
        padded[i, 0, : w.size(1)] = w[0]
    return padded, lens
