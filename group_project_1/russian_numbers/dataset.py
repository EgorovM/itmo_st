from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from russian_numbers.audio import build_mel_transform, build_resampler, waveform_to_log_mel
from russian_numbers.feat_gpu import utterance_cmvn_log_mel


class NumbersAudioDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        target_sr: int = 16_000,
        n_mels: int = 80,
        train: bool = False,
        freq_mask: int = 12,
        time_mask: int = 40,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.train = train
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.mel = build_mel_transform(target_sr, n_mels)
        self._resamplers: dict[int, torch.nn.Module] = {}

    def _get_resampler(self, sr: int) -> torch.nn.Module | None:
        if sr not in self._resamplers:
            self._resamplers[sr] = build_resampler(sr, self.target_sr)
        return self._resamplers[sr]

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, log_mel: Tensor) -> Tensor:
        if not self.train:
            return log_mel
        x = log_mel.clone()
        # SpecAugment-style (on log-mel)
        if self.freq_mask > 0 and random.random() < 0.5:
            f = random.randint(1, self.freq_mask)
            f0 = random.randint(0, max(0, x.size(-2) - f))
            x[:, f0 : f0 + f, :] = 0
        if self.time_mask > 0 and random.random() < 0.5:
            t = random.randint(1, self.time_mask)
            if x.size(-1) > t:
                t0 = random.randint(0, x.size(-1) - t)
                x[:, :, t0 : t0 + t] = 0
        # light Gaussian noise on features
        if random.random() < 0.3:
            x = x + torch.randn_like(x) * 0.015
        return x

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, int]:
        row = self.df.iloc[idx]
        path = self.data_root / row["filename"]
        transcription = str(int(row["transcription"]))
        sr = int(row["samplerate"])
        wav, file_sr = torchaudio_load_mono(path)
        if file_sr != sr:
            sr = int(file_sr)
        resampler = self._get_resampler(sr)
        log_mel = waveform_to_log_mel(wav, sr, self.target_sr, self.mel, resampler)
        log_mel = self._augment(log_mel)
        targets = text_to_targets(transcription)
        return log_mel.squeeze(0), targets, log_mel.size(-1)


def torchaudio_load_mono(path: Path) -> tuple[Tensor, int]:
    import torchaudio

    p = str(path)
    if p.lower().endswith(".wav"):
        try:
            wav, sr = torchaudio.load(p, backend="soundfile")
        except (TypeError, RuntimeError, OSError):
            wav, sr = torchaudio.load(p)
    else:
        wav, sr = torchaudio.load(p)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav, int(sr)


def text_to_targets(text: str) -> Tensor:
    return torch.tensor([ord(c) - ord("0") for c in text], dtype=torch.long)


class NumbersTestDataset(Dataset):
    """Test CSV: filename, ext, samplerate (no transcription)."""

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        target_sr: int = 16_000,
        n_mels: int = 80,
        return_waveform: bool = False,
        utterance_cmvn: bool = False,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.return_waveform = return_waveform
        self.utterance_cmvn = bool(utterance_cmvn)
        self.mel = None if return_waveform else build_mel_transform(target_sr, n_mels)
        self._resamplers: dict[int, torch.nn.Module] = {}

    def _get_resampler(self, sr: int) -> torch.nn.Module | None:
        if sr not in self._resamplers:
            self._resamplers[sr] = build_resampler(sr, self.target_sr)
        return self._resamplers[sr]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[Tensor, int, str]:
        row = self.df.iloc[idx]
        path = self.data_root / row["filename"]
        sr = int(row["samplerate"])
        wav, file_sr = torchaudio_load_mono(path)
        if file_sr != sr:
            sr = int(file_sr)
        resampler = self._get_resampler(sr)
        if resampler is not None:
            wav = resampler(wav)
        wav = wav.contiguous().float()
        rel = str(row["filename"])
        if self.return_waveform:
            return wav, int(wav.size(1)), rel
        assert self.mel is not None
        log_mel = waveform_to_log_mel(
            wav, self.target_sr, self.target_sr, self.mel, None
        )
        if self.utterance_cmvn:
            log_mel = utterance_cmvn_log_mel(log_mel)
        return log_mel.squeeze(0), log_mel.size(-1), rel


def collate_test(
    batch: list[tuple[Tensor, int, str]],
) -> tuple[Tensor, Tensor, list[str]]:
    mels = [b[0] for b in batch]
    lengths = torch.tensor([b[1] for b in batch], dtype=torch.long)
    names = [b[2] for b in batch]
    max_t = int(lengths.max().item())
    max_f = mels[0].size(0)
    padded = torch.zeros(len(batch), max_f, max_t, dtype=mels[0].dtype)
    for i, m in enumerate(mels):
        padded[i, :, : m.size(1)] = m
    return padded, lengths, names


def collate_test_wave(
    batch: list[tuple[Tensor, int, str]],
) -> tuple[Tensor, Tensor, list[str]]:
    from russian_numbers.feat_gpu import pad_wave_batch

    waves = [b[0] for b in batch]
    names = [b[2] for b in batch]
    padded, wav_lens = pad_wave_batch(waves)
    return padded, wav_lens, names


def collate_fn(
    batch: list[tuple[Tensor, Tensor, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    mels = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    lengths = torch.tensor([b[2] for b in batch], dtype=torch.long)
    max_t = int(lengths.max().item())
    max_f = mels[0].size(0)
    padded = torch.zeros(len(batch), max_f, max_t, dtype=mels[0].dtype)
    for i, m in enumerate(mels):
        padded[i, :, : m.size(1)] = m
    target_lens = torch.tensor([t.numel() for t in tgts], dtype=torch.long)
    targets_cat = torch.cat(tgts, dim=0)
    return padded, targets_cat, lengths, target_lens
