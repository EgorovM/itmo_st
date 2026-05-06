"""Test-time augmentation: temporal resampling + align-mean of CTC logits."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def resample_waveform_1d(wav: torch.Tensor, speed: float) -> torch.Tensor:
    """
    Linear resampling along time (approx. playback speed change).
    wav: (T,) float32
    """
    if speed <= 0:
        raise ValueError("speed must be positive")
    t = wav.numel()
    new_t = max(16, int(t / speed))
    x = wav.view(1, 1, -1)
    y = F.interpolate(x, size=new_t, mode="linear", align_corners=False)
    return y.view(-1)


def interpolate_logits_time(logits_tc: torch.Tensor, target_t: int) -> torch.Tensor:
    """logits (T, C) -> (target_t, C) linear along time."""
    if logits_tc.size(0) == target_t:
        return logits_tc
    x = logits_tc.transpose(0, 1).unsqueeze(0)  # (1, C, T)
    y = F.interpolate(x, size=target_t, mode="linear", align_corners=False)
    return y.squeeze(0).transpose(0, 1)


def tta_average_logits_per_utterance(logits_by_speed: list[torch.Tensor]) -> torch.Tensor:
    """
    List of (T_i, C) from the same utterance at different speeds.
    Aligns all to the middle entry's length, then mean in float32.
    """
    if not logits_by_speed:
        raise ValueError("empty logits list")
    mid = len(logits_by_speed) // 2
    t_ref = logits_by_speed[mid].size(0)
    parts = [interpolate_logits_time(lg.float(), t_ref) for lg in logits_by_speed]
    return torch.stack(parts, dim=0).mean(dim=0)


def pad_logits_batch(
    logits_list: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variable-length (T_i, C) on same device/dtype -> (B, T_max, C), (B,) lengths."""
    if not logits_list:
        raise ValueError("empty list")
    c = logits_list[0].size(-1)
    lens = torch.tensor([x.size(0) for x in logits_list], dtype=torch.long, device=logits_list[0].device)
    tm = int(lens.max().item())
    out = torch.zeros(len(logits_list), tm, c, dtype=logits_list[0].dtype, device=logits_list[0].device)
    for i, x in enumerate(logits_list):
        out[i, : x.size(0)] = x
    return out, lens


def parse_speed_list(s: str) -> tuple[float, ...]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("need at least one speed factor")
    return tuple(float(x) for x in parts)


@torch.no_grad()
def forward_bpe_tta_logits(
    model: torch.nn.Module,
    feat: torch.nn.Module,
    wavs: torch.Tensor,
    wav_lens: torch.Tensor,
    speeds: tuple[float, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    BPE-only forward: per-utterance multi-speed, align-mean logits, pad batch.
    wavs: (B, 1, T), wav_lens: (B,)
    Returns logits (B, T_max, C), enc_lens (B,) on *device*.
    """
    from torch import amp as torch_amp

    from russian_numbers.feat_gpu import LogMelGpu, wav_lengths_to_mel_lengths

    if not isinstance(feat, LogMelGpu):
        raise TypeError("TTA expects LogMelGpu feature extractor")
    model.eval()
    feat.eval()
    bsz = wavs.size(0)
    merged: list[torch.Tensor] = []
    for b in range(bsz):
        w = wavs[b, 0, : int(wav_lens[b].item())].contiguous()
        per_spd: list[torch.Tensor] = []
        for spd in speeds:
            wr = resample_waveform_1d(w, spd)
            w_in = wr.unsqueeze(0).unsqueeze(0)
            with torch_amp.autocast(device_type=device.type, enabled=False):
                mels = feat(w_in)
            wl = torch.tensor([wr.numel()], device=device, dtype=torch.long)
            mel_len = wav_lengths_to_mel_lengths(wl).clamp(max=mels.size(-1))
            with torch_amp.autocast(
                device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
            ):
                logits, enc = model(mels, mel_len)
            t_use = int(enc[0].item())
            per_spd.append(logits[0, :t_use].float())
        avg = tta_average_logits_per_utterance(per_spd)
        merged.append(avg.to(device))
    logits_padded, lens = pad_logits_batch(merged)
    return logits_padded, lens
