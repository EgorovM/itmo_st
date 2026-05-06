from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from russian_numbers.audio import build_mel_transform, build_resampler, waveform_to_log_mel
from russian_numbers.feat_gpu import utterance_cmvn_log_mel
from russian_numbers.bpe_tokenizer import load_bpe_tokenizer
from russian_numbers.dataset import text_to_targets, torchaudio_load_mono
from russian_numbers.russian_labels import augment_ru_phrase, int_to_ru_words


class BpeNumbersDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        tokenizer_path: Path,
        target_sr: int = 16_000,
        n_mels: int = 80,
        train: bool = False,
        freq_mask: int = 20,
        time_mask: int = 64,
        label_augment_p: float = 0.38,
        speed_perturb_p: float = 0.52,
        speed_factors: tuple[float, ...] = (0.90, 0.94, 0.96, 1.04, 1.08, 1.12, 1.14),
        return_waveform: bool = False,
        mel_noise_std: float = 0.025,
        mel_noise_p: float = 0.40,
        spec_mask_passes: int = 2,
        gain_jitter: float = 0.18,
        gain_jitter_p: float = 0.40,
        pitch_shift_p: float = 0.0,
        pitch_semitones_max: int = 2,
        pitch_n_fft: int = 256,
        apply_pitch_in_dataset: bool = True,
        reverb_p: float = 0.0,
        reverb_mix_max: float = 0.4,
        band_limit_p: float = 0.0,
        lowpass_hz_min: float = 2800.0,
        lowpass_hz_max: float = 7200.0,
        wave_noise_p: float = 0.0,
        wave_noise_snr_min: float = 8.0,
        wave_noise_snr_max: float = 32.0,
        utterance_cmvn: bool = False,
        preload_audio: bool = False,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.tokenizer = load_bpe_tokenizer(Path(tokenizer_path))
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.train = train
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.label_augment_p = label_augment_p
        self.speed_perturb_p = speed_perturb_p
        self.speed_factors = speed_factors
        self.return_waveform = return_waveform
        self.mel_noise_std = mel_noise_std
        self.mel_noise_p = mel_noise_p
        self.spec_mask_passes = max(1, int(spec_mask_passes))
        self.gain_jitter = gain_jitter
        self.gain_jitter_p = gain_jitter_p
        self.pitch_shift_p = pitch_shift_p
        self.pitch_semitones_max = max(0, int(pitch_semitones_max))
        self.pitch_n_fft = max(128, int(pitch_n_fft))
        self.apply_pitch_in_dataset = bool(apply_pitch_in_dataset)
        self.reverb_p = float(reverb_p)
        self.reverb_mix_max = max(0.05, float(reverb_mix_max))
        self.band_limit_p = float(band_limit_p)
        self.lowpass_hz_min = float(lowpass_hz_min)
        self.lowpass_hz_max = float(lowpass_hz_max)
        self.wave_noise_p = float(wave_noise_p)
        self.wave_noise_snr_min = float(wave_noise_snr_min)
        self.wave_noise_snr_max = float(wave_noise_snr_max)
        self.utterance_cmvn = bool(utterance_cmvn)
        self.mel = None if return_waveform else build_mel_transform(target_sr, n_mels)
        self._resamplers: dict[tuple[int, int], torch.nn.Module] = {}
        self._audio_cache: list[Tensor] | None = None
        if preload_audio:
            self._build_audio_cache()

    def _build_audio_cache(self) -> None:
        """Resample to target_sr, float32 CPU — no train aug (aug stays in __getitem__)."""
        n = len(self.df)
        self._audio_cache = []
        try:
            from tqdm import tqdm

            it = tqdm(range(n), desc="preload_audio", unit="utt")
        except ImportError:
            it = range(n)
        for idx in it:
            row = self.df.iloc[idx]
            path = self.data_root / row["filename"]
            wav, file_sr = torchaudio_load_mono(path)
            sr = int(file_sr)
            resampler = self._get_resampler(sr, self.target_sr)
            if resampler is not None:
                wav = resampler(wav)
            self._audio_cache.append(wav.contiguous().float())
        nbytes = sum(x.numel() * x.element_size() for x in self._audio_cache)
        print(f"preload_audio: cached {n} clips, ~{nbytes / (1024**3):.2f} GiB CPU RAM", flush=True)

    def _get_resampler(self, src: int, dst: int) -> torch.nn.Module | None:
        key = (src, dst)
        if key not in self._resamplers:
            self._resamplers[key] = build_resampler(src, dst)
        return self._resamplers[key]

    def __len__(self) -> int:
        return len(self.df)

    def _speed_perturb_waveform(self, wav: Tensor) -> Tensor:
        """Linear time resampling (duration change) ≈ playback speed change."""
        if not self.train or random.random() > self.speed_perturb_p:
            return wav
        factor = float(random.choice(self.speed_factors))
        t = wav.size(1)
        new_t = max(16, int(t / factor))
        return F.interpolate(
            wav.unsqueeze(0), size=new_t, mode="linear", align_corners=False
        ).squeeze(0)

    def _gain_jitter_waveform(self, wav: Tensor) -> Tensor:
        """Random multiplicative gain (simulates mic level / distance); keeps in [-1, 1]."""
        if (
            not self.train
            or self.gain_jitter <= 0
            or random.random() > self.gain_jitter_p
        ):
            return wav
        g = 1.0 + random.uniform(-self.gain_jitter, self.gain_jitter)
        return (wav * g).clamp(-1.0, 1.0)

    def _pitch_shift_waveform(self, wav: Tensor, sample_rate: int) -> Tensor:
        """Random semitone shift (torchaudio); ~same duration as speed-only aug."""
        if (
            not self.apply_pitch_in_dataset
            or not self.train
            or self.pitch_shift_p <= 0
            or random.random() > self.pitch_shift_p
            or self.pitch_semitones_max <= 0
        ):
            return wav
        import torchaudio.functional as ta_f

        choices = [
            i
            for i in range(-self.pitch_semitones_max, self.pitch_semitones_max + 1)
            if i != 0
        ]
        if not choices:
            return wav
        n_steps = int(random.choice(choices))
        try:
            # Smaller n_fft than default 512 cuts CPU time a lot (aug-quality tradeoff).
            out = ta_f.pitch_shift(
                wav.float(),
                int(sample_rate),
                n_steps=n_steps,
                n_fft=self.pitch_n_fft,
            )
            return out.to(dtype=wav.dtype).clamp(-1.0, 1.0)
        except Exception:
            return wav

    def _synthetic_reverb_waveform(self, wav: Tensor) -> Tensor:
        """Short synthetic RIR convolution + dry/wet mix (room / channel diversity)."""
        if not self.train or self.reverb_p <= 0 or random.random() > self.reverb_p:
            return wav
        t = int(wav.size(1))
        if t < 800:
            return wav
        import torchaudio.functional as taf

        l_rir = min(10_000, max(600, t // 2))
        decay = random.uniform(2.5, 12.0)
        t_lin = torch.linspace(0.0, 1.0, l_rir, dtype=wav.dtype, device=wav.device)
        env = torch.exp(-decay * t_lin * 4.5)
        rir = torch.randn(1, l_rir, dtype=wav.dtype, device=wav.device) * env
        rir = rir / (rir.abs().max() + 1e-8)
        try:
            wet = taf.fftconvolve(wav, rir)[..., :t]
        except Exception:
            return wav
        rms_d = wav.pow(2).mean().sqrt().clamp(min=1e-8)
        rms_w = wet.pow(2).mean().sqrt().clamp(min=1e-8)
        wet = wet * (rms_d / rms_w)
        mix = random.uniform(0.06, min(0.55, self.reverb_mix_max))
        out = (1.0 - mix) * wav + mix * wet
        return out.clamp(-1.0, 1.0)

    def _band_limit_waveform(self, wav: Tensor) -> Tensor:
        """Random low-pass (telephone / cheap mic / codec-ish band-limiting)."""
        if not self.train or self.band_limit_p <= 0 or random.random() > self.band_limit_p:
            return wav
        import torchaudio.functional as taf

        lo, hi = self.lowpass_hz_min, self.lowpass_hz_max
        if hi < lo:
            lo, hi = hi, lo
        nyq = 0.49 * float(self.target_sr)
        c = random.uniform(lo, hi)
        c = min(c, nyq)
        try:
            return taf.lowpass_biquad(wav, self.target_sr, cutoff_freq=c).clamp(
                -1.0, 1.0
            )
        except Exception:
            return wav

    def _waveform_noise_snr(self, wav: Tensor) -> Tensor:
        """Additive white noise at random SNR (background / sensor noise)."""
        if not self.train or self.wave_noise_p <= 0 or random.random() > self.wave_noise_p:
            return wav
        lo, hi = self.wave_noise_snr_min, self.wave_noise_snr_max
        if hi < lo:
            lo, hi = hi, lo
        snr_db = random.uniform(lo, hi)
        sig_pow = wav.pow(2).mean().clamp(min=1e-10)
        noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        noise = torch.randn_like(wav) * noise_pow.sqrt()
        return (wav + noise).clamp(-1.0, 1.0)

    def _spec_augment(self, log_mel: Tensor) -> Tensor:
        if not self.train:
            return log_mel
        x = log_mel.clone()
        for _ in range(self.spec_mask_passes):
            if self.freq_mask > 0 and random.random() < 0.5:
                f = random.randint(1, self.freq_mask)
                f0 = random.randint(0, max(0, x.size(-2) - f))
                x[:, f0 : f0 + f, :] = 0
            if self.time_mask > 0 and random.random() < 0.5:
                t = random.randint(1, self.time_mask)
                if x.size(-1) > t:
                    t0 = random.randint(0, x.size(-1) - t)
                    x[:, :, t0 : t0 + t] = 0
        if self.mel_noise_std > 0 and random.random() < self.mel_noise_p:
            x = x + torch.randn_like(x) * self.mel_noise_std
        return x

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, int, Tensor]:
        row = self.df.iloc[idx]
        n = int(row["transcription"])
        digit_targets = text_to_targets(str(n))
        phrase = int_to_ru_words(n)
        if self.train and random.random() < self.label_augment_p:
            phrase = augment_ru_phrase(phrase)
        ids = self.tokenizer.encode(phrase).ids
        if len(ids) == 0:
            ids = self.tokenizer.encode(int_to_ru_words(n)).ids
        targets = torch.tensor(ids, dtype=torch.long)

        if self._audio_cache is not None:
            wav = self._audio_cache[idx]
            if self.train:
                wav = self._speed_perturb_waveform(wav)
        else:
            wav, file_sr = torchaudio_load_mono(self.data_root / row["filename"])
            sr = int(file_sr)
            wav = self._speed_perturb_waveform(wav)
            resampler = self._get_resampler(sr, self.target_sr)
            if resampler is not None:
                wav = resampler(wav)
            wav = wav.contiguous().float()
        wav = self._pitch_shift_waveform(wav, self.target_sr)
        wav = self._gain_jitter_waveform(wav)
        wav = self._band_limit_waveform(wav)
        wav = self._synthetic_reverb_waveform(wav)
        wav = self._waveform_noise_snr(wav)

        if self.return_waveform:
            return wav, targets, int(wav.size(1)), digit_targets

        assert self.mel is not None
        log_mel = waveform_to_log_mel(
            wav, self.target_sr, self.target_sr, self.mel, None
        )
        if self.utterance_cmvn:
            log_mel = utterance_cmvn_log_mel(log_mel)
        log_mel = self._spec_augment(log_mel)
        return log_mel.squeeze(0), targets, log_mel.size(-1), digit_targets


def collate_bpe(
    batch: list[tuple[Tensor, Tensor, int, Tensor]],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    mels = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    lengths = torch.tensor([b[2] for b in batch], dtype=torch.long)
    digit_tgts = [b[3] for b in batch]
    max_t = int(lengths.max().item())
    max_f = mels[0].size(0)
    padded = torch.zeros(len(batch), max_f, max_t, dtype=mels[0].dtype)
    for i, m in enumerate(mels):
        padded[i, :, : m.size(1)] = m
    target_lens = torch.tensor([t.numel() for t in tgts], dtype=torch.long)
    targets_cat = torch.cat(tgts, dim=0)
    digit_tgt_lens = torch.tensor([t.numel() for t in digit_tgts], dtype=torch.long)
    digit_cat = torch.cat(digit_tgts, dim=0)
    return padded, targets_cat, lengths, target_lens, digit_cat, digit_tgt_lens


def collate_bpe_wave(
    batch: list[tuple[Tensor, Tensor, int, Tensor]],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    from russian_numbers.feat_gpu import pad_wave_batch

    waves = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    wav_lens = torch.tensor([b[2] for b in batch], dtype=torch.long)
    digit_tgts = [b[3] for b in batch]
    padded, _ = pad_wave_batch(waves)
    target_lens = torch.tensor([t.numel() for t in tgts], dtype=torch.long)
    targets_cat = torch.cat(tgts, dim=0)
    digit_tgt_lens = torch.tensor([t.numel() for t in digit_tgts], dtype=torch.long)
    digit_cat = torch.cat(digit_tgts, dim=0)
    return padded, targets_cat, wav_lens, target_lens, digit_cat, digit_tgt_lens
