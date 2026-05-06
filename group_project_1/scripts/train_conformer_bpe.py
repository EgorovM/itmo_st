#!/usr/bin/env python3
"""Train FastConformer + CTC on BPE targets (Russian words), heavy GPU utilization."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings(
    "ignore",
    message=".*StreamingMediaDecoder.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*torchcodec.*",
    category=UserWarning,
)

import torch
from torch import nn
from torch import amp as torch_amp
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm

from russian_numbers.bpe_tokenizer import load_bpe_tokenizer
from russian_numbers.config import data_root
from russian_numbers.conformer_am import (
    FastConformerBpeDigitCTC,
    FastConformerCTC,
    count_parameters,
)
from russian_numbers.ctc_beam import decode_batch_greedy, decode_batch_greedy_digits, hyps_to_digit_strings
from russian_numbers.dataset_bpe import BpeNumbersDataset, collate_bpe, collate_bpe_wave
from russian_numbers.feat_gpu import (
    LogMelGpu,
    apply_pitch_shift_gpu,
    wav_lengths_to_mel_lengths,
)
from russian_numbers.speaker_saliency_mask import (
    apply_speaker_saliency_mask_batch,
    load_speaker_cnn,
)
from russian_numbers.metrics import competition_score
from russian_numbers.model import DigitCTC


def _dataloader_worker_init(_worker_id: int) -> None:
    """Avoid OpenMP/torch thread oversubscription inside forked workers (faster CPU mel + I/O)."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)


def _state_dict_for_save(model: torch.nn.Module) -> dict:
    m = model
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod  # type: ignore[assignment]
    return m.state_dict()


def _unwrap_model(m: nn.Module) -> nn.Module:
    return m._orig_mod if hasattr(m, "_orig_mod") else m  # type: ignore[no-any-return]


def _is_multitask_model(model: nn.Module) -> bool:
    return hasattr(_unwrap_model(model), "head_digit")


def _init_multitask_from_bpe_only_ckpt(
    model: nn.Module,
    init_path: Path,
    device: torch.device,
    num_tokens: int,
    args: argparse.Namespace,
) -> None:
    """Copy subsample + encoder + BPE linear head from a BPE-only checkpoint; digit (+coupling) stay random."""
    ck = torch.load(init_path, map_location=device, weights_only=False)
    if ck.get("multitask"):
        raise SystemExit("--init-bpe-checkpoint must point to a BPE-only checkpoint (--lambda-digit 0).")
    if int(ck.get("num_tokens", -1)) != num_tokens:
        raise SystemExit(
            f"Tokenizer size mismatch: ckpt num_tokens={ck.get('num_tokens')} vs current {num_tokens}."
        )
    for name, key in (
        ("d_model", "d_model"),
        ("ffn_dim", "ffn_dim"),
        ("num_heads", "num_heads"),
        ("num_layers", "num_layers"),
        ("conv_kernel", "conv_kernel"),
    ):
        if int(ck[key]) != getattr(args, name):
            raise SystemExit(
                f"Architecture mismatch for --init-bpe-checkpoint: {key}={ck[key]} vs CLI {name}={getattr(args, name)}."
            )
    ref = FastConformerCTC(
        n_mels=80,
        d_model=int(ck["d_model"]),
        num_heads=int(ck["num_heads"]),
        ffn_dim=int(ck["ffn_dim"]),
        num_layers=int(ck["num_layers"]),
        depthwise_conv_kernel_size=int(ck["conv_kernel"]),
        dropout=float(ck.get("dropout", 0.1)),
        num_tokens=num_tokens,
    ).to(device)
    ref.load_state_dict(ck["model"], strict=True)
    m = _unwrap_model(model)
    m.subsample.load_state_dict(ref.subsample.state_dict())
    m.encoder.load_state_dict(ref.encoder.state_dict())
    if m.coupled_heads:
        m.head_bpe_pre.load_state_dict(ref.head.state_dict())
        m.head_bpe.load_state_dict(ref.head.state_dict())
    else:
        m.head_bpe.load_state_dict(ref.head.state_dict())
    print(
        f"Initialized multitask from BPE-only weights: {init_path} "
        "(subsample+encoder+BPE head; digit head + coupling layers random)."
    )


def _load_resume_bpe_only_ckpt(
    model: nn.Module,
    resume_path: Path,
    device: torch.device,
    num_tokens: int,
    blank_index: int,
    args: argparse.Namespace,
) -> None:
    """Full weight load for BPE-only fine-tune from ``best_conformer_bpe.pt``."""
    ck = torch.load(resume_path, map_location=device, weights_only=False)
    if ck.get("multitask"):
        raise SystemExit("--resume-bpe-checkpoint must be a BPE-only checkpoint (multitask=False).")
    if int(ck.get("num_tokens", -1)) != num_tokens:
        raise SystemExit(
            f"Tokenizer size mismatch: ckpt num_tokens={ck.get('num_tokens')} vs current {num_tokens}."
        )
    if int(ck.get("blank_index", -1)) != blank_index:
        raise SystemExit(
            f"blank_index mismatch: ckpt {ck.get('blank_index')} vs current {blank_index}."
        )
    for arg_attr, ck_key in (
        ("d_model", "d_model"),
        ("ffn_dim", "ffn_dim"),
        ("num_heads", "num_heads"),
        ("num_layers", "num_layers"),
        ("conv_kernel", "conv_kernel"),
    ):
        if int(ck[ck_key]) != getattr(args, arg_attr):
            raise SystemExit(
                f"Architecture mismatch for --resume-bpe-checkpoint: {ck_key}={ck[ck_key]} vs CLI --{arg_attr.replace('_', '-')}={getattr(args, arg_attr)}."
            )
    m = _unwrap_model(model)
    m.load_state_dict(ck["model"], strict=True)
    print(f"Resumed BPE-only weights from {resume_path} (full state_dict).")


def _parse_speed_factors(s: str) -> tuple[float, ...]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise SystemExit("--speed-factors must list at least one float.")
    return tuple(float(x) for x in parts)


@torch.no_grad()
def eval_dev_digits(
    model: nn.Module,
    device: torch.device,
    ds: BpeNumbersDataset,
    train_spk: set[str],
    tokenizer: Tokenizer,
    blank_index: int,
    batch_size: int,
    feat: LogMelGpu | None,
    use_wave: bool,
) -> tuple[float, float, float]:
    model.eval()
    if feat is not None:
        feat.eval()
    multitask = _is_multitask_model(model)
    ev_kw: dict = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(8, max(0, (os.cpu_count() or 8) - 1)),
        collate_fn=collate_bpe_wave if use_wave else collate_bpe,
        pin_memory=device.type == "cuda",
    )
    if ev_kw["num_workers"] > 0:
        ev_kw["persistent_workers"] = True
        ev_kw["prefetch_factor"] = 4
        ev_kw["worker_init_fn"] = _dataloader_worker_init
    loader = DataLoader(ds, **ev_kw)
    hyps_digit_head: list[str] = []
    hyps_ru: list[str] = []
    for batch in tqdm(loader, desc="dev eval", leave=False):
        if use_wave and feat is not None:
            wavs, _, wav_lens, _, _, _ = batch
            wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
            wav_lens = wav_lens.to(device, non_blocking=True)
            with torch_amp.autocast(device_type=device.type, enabled=False):
                mels = feat(wavs)
            mel_lens = wav_lengths_to_mel_lengths(wav_lens).clamp(max=mels.size(-1))
        else:
            mels, _, mel_lens, _, _, _ = batch
            mels = mels.to(device, non_blocking=True)
            mel_lens = mel_lens.to(device, non_blocking=True)
        with torch_amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            if multitask:
                logits_bpe, logits_digit, enc_lens = model(mels, mel_lens)
                hyps_digit_head.extend(
                    decode_batch_greedy_digits(logits_digit, enc_lens)
                )
                hyps_ru.extend(
                    decode_batch_greedy(logits_bpe, enc_lens, blank_index, tokenizer)
                )
            else:
                logits, enc_lens = model(mels, mel_lens)
                hyps_ru.extend(
                    decode_batch_greedy(logits, enc_lens, blank_index, tokenizer)
                )
    refs: list[str] = []
    ind_flags: list[bool] = []
    for i in range(len(ds)):
        row = ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)
    if multitask:
        mi, mo, hmean, _ = competition_score(refs, hyps_digit_head, ind_flags)
        mi_b, mo_b, h_b, _ = competition_score(
            refs, hyps_to_digit_strings(hyps_ru), ind_flags
        )
        print(
            f"  (bpe+RU-parser diagnostic) inD={mi_b*100:.2f}% ooD={mo_b*100:.2f}% "
            f"harmonic={h_b*100:.2f}%"
        )
        return mi, mo, hmean
    hyps_digit = hyps_to_digit_strings(hyps_ru)
    mi, mo, hmean, _ = competition_score(refs, hyps_digit, ind_flags)
    return mi, mo, hmean


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Train batch size (larger = faster if VRAM allows; dev eval uses min(64, batch_size)).",
    )
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument(
        "--tokenizer",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/bpe/tokenizer.json",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/checkpoints_conformer",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="DataLoader workers: parallel NFS reads (+ CPU mel if --no-gpu-mel). "
        "Default CUDA path uses workers for WAV only, mel batched on GPU — use 4–8. "
        "0 = main-thread I/O only (very slow).",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=12,
        help="Per-worker batches prefetched when num_workers>0 (ignored if num_workers=0).",
    )
    p.add_argument("--d-model", type=int, default=144)
    p.add_argument("--ffn-dim", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--conv-kernel", type=int, default=15)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument(
        "--compile",
        action="store_true",
        help=(
            "Enable torch.compile (mode=reduce-overhead) on CUDA. Off by default — avoids Dynamo "
            "warmup/overhead; use only if you measure a net win after the first epochs."
        ),
    )
    p.add_argument(
        "--no-gpu-mel",
        action="store_true",
        help=(
            "CPU log-mel inside each worker (heavy MelSpectrogram per sample). "
            "Usually slower than the default: batched LogMelGpu on CUDA + workers loading WAV only. "
            "Use only if the GPU-mel path misbehaves or for debugging."
        ),
    )
    p.add_argument(
        "--max-params",
        type=int,
        default=5_000_000,
        help="Abort if trainable parameters exceed this (competition cap).",
    )
    p.add_argument(
        "--lambda-digit",
        type=float,
        default=0.35,
        help="Multi-task: weight for digit CTC loss (0 = BPE-only FastConformerCTC, no digit head).",
    )
    p.add_argument(
        "--coupled-heads",
        action="store_true",
        help=(
            "Multi-task only: BPE and digit heads exchange per-frame context (preview BPE → digit; "
            "digit logits → final BPE). Single coupled forward; both CTC losses backprop through "
            "the chain. Incompatible with checkpoints trained without this flag."
        ),
    )
    p.add_argument(
        "--init-bpe-checkpoint",
        type=str,
        default=None,
        help=(
            "Multi-task only: load subsample, encoder, and BPE head from a BPE-only "
            "best_conformer_bpe.pt (digit CTC + coupling MLPs randomly initialized). "
            "Use for fine-tune after training --lambda-digit 0 with matching --d-model / layers."
        ),
    )
    p.add_argument(
        "--resume-bpe-checkpoint",
        type=str,
        default=None,
        help=(
            "BPE-only (--lambda-digit 0): load full model state_dict from a previous "
            "best_conformer_bpe.pt for acoustic fine-tuning. Match tokenizer + architecture flags. "
            "Typical: lower --lr (e.g. 4e-4), fewer --epochs, stronger --freq-mask / --time-mask "
            "to narrow the inD vs ooD gap on dev."
        ),
    )
    p.add_argument(
        "--freq-mask",
        type=int,
        default=20,
        help="SpecAugment max freq mask (mel bins). Default tuned for better ooD speakers.",
    )
    p.add_argument(
        "--time-mask",
        type=int,
        default=64,
        help="SpecAugment max time mask (frames). Default tuned for better ooD speakers.",
    )
    p.add_argument(
        "--spec-mask-passes",
        type=int,
        default=2,
        help="Independent freq/time mask rounds per sample (2+ helps ooD; more = harder task).",
    )
    p.add_argument("--label-augment-p", type=float, default=0.38, help="Russian phrase text aug p.")
    p.add_argument(
        "--speed-perturb-p",
        type=float,
        default=0.52,
        help="Playback speed perturb probability (higher → more tempo robustness / ooD).",
    )
    p.add_argument(
        "--speed-factors",
        type=str,
        default="0.90,0.94,0.96,1.04,1.08,1.12,1.14",
        help="Comma-separated speed factors for resampling (wider → more ooD robustness).",
    )
    p.add_argument("--mel-noise-std", type=float, default=0.025, help="Gaussian noise on log-mel.")
    p.add_argument("--mel-noise-p", type=float, default=0.40, help="Probability of mel noise.")
    p.add_argument(
        "--gain-jitter",
        type=float,
        default=0.18,
        help="Max relative gain swing ±value on waveform (mic level / distance); 0=off.",
    )
    p.add_argument(
        "--gain-jitter-p",
        type=float,
        default=0.40,
        help="Probability of gain jitter when --gain-jitter > 0.",
    )
    p.add_argument(
        "--pitch-shift-p",
        type=float,
        default=0.0,
        help="Probability of pitch shift per clip; default 0 (slow torchaudio pitch_shift). On CUDA+GPU-mel, pitch runs on GPU when p>0.",
    )
    p.add_argument(
        "--pitch-semitones-max",
        type=int,
        default=2,
        help="Max |semitones| for pitch aug (integer steps in ±1..max).",
    )
    p.add_argument(
        "--pitch-n-fft",
        type=int,
        default=256,
        help="torchaudio pitch_shift n_fft (default 256; 512=better quality, slower).",
    )
    p.add_argument(
        "--pitch-on-cpu",
        action="store_true",
        help=(
            "Apply pitch in DataLoader workers (CPU) instead of on GPU after batching. "
            "Default on CUDA: GPU pitch before LogMel when not using --no-gpu-mel."
        ),
    )
    p.add_argument(
        "--aug-ood",
        action="store_true",
        help=(
            "Explicit ooD-oriented preset (between new defaults and --aug-strong-ood): "
            "stronger masks, wider speed, more mel noise and gain jitter (no pitch)."
        ),
    )
    p.add_argument(
        "--aug-strong-ood",
        action="store_true",
        help=(
            "Maximum shipped preset for dev ooD vs inD: heavy SpecAugment, wide speed, gain, mel noise "
            "(no pitch — too slow). Mutually exclusive with --aug-ood. Combine with --resume-bpe-checkpoint for fine-tune."
        ),
    )
    p.add_argument(
        "--no-augment",
        action="store_true",
        help=(
            "Disable all training augmentations (SpecAugment, speed perturb, label aug, mel noise, "
            "gain jitter). Use e.g. for conservative BPE-only fine-tune from a strong checkpoint. "
            "Mutually exclusive with --aug-ood / --aug-strong-ood."
        ),
    )
    p.add_argument(
        "--utterance-cmvn",
        action="store_true",
        help=(
            "Per-utterance log-mel mean/var over time (before SpecAugment in train). Applied at "
            "eval too — saved in checkpoint for decode scripts."
        ),
    )
    p.add_argument(
        "--reverb-p",
        type=float,
        default=0.0,
        help="Synthetic RIR reverb probability (waveform, after resample). --aug-ood presets enable.",
    )
    p.add_argument(
        "--reverb-mix-max",
        type=float,
        default=0.4,
        help="Upper bound for random dry/wet mix when reverb applies.",
    )
    p.add_argument(
        "--band-limit-p",
        type=float,
        default=0.0,
        help="Random low-pass (telephone/band-limit) probability.",
    )
    p.add_argument("--lowpass-hz-min", type=float, default=2800.0)
    p.add_argument("--lowpass-hz-max", type=float, default=7200.0)
    p.add_argument(
        "--wave-noise-p",
        type=float,
        default=0.0,
        help="Additive waveform white noise at random SNR (probability per clip).",
    )
    p.add_argument("--wave-noise-snr-min", type=float, default=8.0)
    p.add_argument("--wave-noise-snr-max", type=float, default=32.0)
    p.add_argument(
        "--saliency-speaker-ckpt",
        type=str,
        default=None,
        help=(
            "MelSpkIdCNN checkpoint from scripts/train_speaker_mel_cnn.py. "
            "Grad-CAM (predicted class) + probabilistic mask (Sameti et al., arXiv:2510.09528). "
            "Requires GPU log-mel (no --no-gpu-mel). Train-only aug."
        ),
    )
    p.add_argument(
        "--saliency-mask-p",
        type=float,
        default=0.0,
        help="Per-utterance probability to apply saliency mask (default: 0.1 if --saliency-speaker-ckpt set).",
    )
    p.add_argument(
        "--saliency-max-per-batch",
        type=int,
        default=12,
        help="When saliency is on: cap Grad-CAM calls per batch (others in batch keep unmasked mel for that step). "
        "0 = no cap (slow with large --batch-size).",
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Run full dev CER every N epochs (1 = each epoch). Skipped epochs save last.pt but do not refresh dev metrics or best.pt.",
    )
    p.add_argument(
        "--preload-audio",
        action="store_true",
        help="Load all train+dev waveforms into RAM once (16 kHz float32). Removes per-epoch NFS/disk reads; "
        "speed perturb runs after resample (ordering differs slightly from the non-preload path). Typical ~2–6 GiB.",
    )
    p.add_argument(
        "--fast-gpu",
        action="store_true",
        help="Throughput preset for large GPUs (e.g. H100/H200): enables --preload-audio, raises num_workers and "
        "prefetch. Then increase --batch-size until GPU utilization is high (model is small vs GPU).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast_gpu:
        import os

        args.preload_audio = True
        cpu_c = os.cpu_count() or 16
        args.num_workers = min(32, max(12, cpu_c - 2))
        args.prefetch_factor = max(int(args.prefetch_factor), 16)
        print(
            f"fast-gpu: --preload-audio, num_workers={args.num_workers}, "
            f"prefetch_factor={args.prefetch_factor}. "
            "Raise --batch-size (try 512–1536) until the GPU stays busy.",
            flush=True,
        )
    aug_flags = int(args.no_augment) + int(args.aug_ood) + int(args.aug_strong_ood)
    if aug_flags > 1:
        raise SystemExit("Pick at most one of --no-augment, --aug-ood, --aug-strong-ood.")
    if args.no_augment:
        args.freq_mask = 0
        args.time_mask = 0
        args.spec_mask_passes = 1
        args.speed_perturb_p = 0.0
        args.label_augment_p = 0.0
        args.mel_noise_std = 0.0
        args.mel_noise_p = 0.0
        args.gain_jitter = 0.0
        args.gain_jitter_p = 0.0
        args.pitch_shift_p = 0.0
        args.utterance_cmvn = False
        args.reverb_p = 0.0
        args.band_limit_p = 0.0
        args.wave_noise_p = 0.0
        args.saliency_mask_p = 0.0
    elif args.aug_ood:
        args.freq_mask = 24
        args.time_mask = 76
        args.spec_mask_passes = 2
        args.speed_perturb_p = 0.58
        args.speed_factors = "0.88,0.92,0.94,0.96,1.04,1.08,1.12,1.16"
        args.label_augment_p = 0.42
        args.mel_noise_std = 0.03
        args.mel_noise_p = 0.44
        args.gain_jitter = 0.22
        args.gain_jitter_p = 0.46
        args.pitch_shift_p = 0.0
        args.utterance_cmvn = True
        args.reverb_p = 0.18
        args.reverb_mix_max = 0.38
        args.band_limit_p = 0.16
        args.lowpass_hz_min = 2800.0
        args.lowpass_hz_max = 7200.0
        args.wave_noise_p = 0.22
        args.wave_noise_snr_min = 12.0
        args.wave_noise_snr_max = 28.0
    elif args.aug_strong_ood:
        args.freq_mask = 28
        args.time_mask = 88
        args.spec_mask_passes = 3
        args.speed_perturb_p = 0.65
        args.speed_factors = "0.86,0.90,0.92,0.96,1.04,1.08,1.12,1.16,1.20"
        args.label_augment_p = 0.46
        args.mel_noise_std = 0.035
        args.mel_noise_p = 0.50
        args.gain_jitter = 0.28
        args.gain_jitter_p = 0.52
        args.pitch_shift_p = 0.0
        args.utterance_cmvn = True
        args.reverb_p = 0.26
        args.reverb_mix_max = 0.45
        args.band_limit_p = 0.24
        args.lowpass_hz_min = 2400.0
        args.lowpass_hz_max = 7600.0
        args.wave_noise_p = 0.30
        args.wave_noise_snr_min = 8.0
        args.wave_noise_snr_max = 32.0
    args.pitch_n_fft = max(128, min(2048, int(args.pitch_n_fft)))

    saliency_ckpt_path: Path | None = None
    if args.saliency_speaker_ckpt:
        saliency_ckpt_path = Path(args.saliency_speaker_ckpt)
        if not saliency_ckpt_path.is_file():
            raise SystemExit(f"--saliency-speaker-ckpt not found: {saliency_ckpt_path}")
        if not args.no_augment and float(args.saliency_mask_p) <= 0.0:
            args.saliency_mask_p = 0.1

    if args.coupled_heads and args.lambda_digit <= 0:
        raise SystemExit("--coupled-heads requires --lambda-digit > 0 (multi-task model).")
    if args.init_bpe_checkpoint and args.lambda_digit <= 0:
        raise SystemExit("--init-bpe-checkpoint is only used with --lambda-digit > 0.")
    if args.resume_bpe_checkpoint and args.lambda_digit > 0:
        raise SystemExit("--resume-bpe-checkpoint is only for BPE-only training (--lambda-digit 0).")
    if args.resume_bpe_checkpoint and args.init_bpe_checkpoint:
        raise SystemExit("Use only one of --resume-bpe-checkpoint or --init-bpe-checkpoint.")
    torch.manual_seed(args.seed)
    dr = Path(args.data_root or data_root())
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    tok_path = Path(args.tokenizer)
    tokenizer = load_bpe_tokenizer(tok_path)
    num_tokens = tokenizer.get_vocab_size()
    blank_index = num_tokens

    use_wave = device.type == "cuda" and not args.no_gpu_mel
    pitch_on_gpu = (
        use_wave and args.pitch_shift_p > 0 and not args.pitch_on_cpu and not args.no_augment
    )
    speed_factors = _parse_speed_factors(args.speed_factors)
    cmvn_on_cpu_mel = bool(args.utterance_cmvn) and not use_wave
    train_ds = BpeNumbersDataset(
        dr / "train.csv",
        dr,
        tok_path,
        train=True,
        return_waveform=use_wave,
        utterance_cmvn=cmvn_on_cpu_mel,
        freq_mask=args.freq_mask,
        time_mask=args.time_mask,
        label_augment_p=args.label_augment_p,
        speed_perturb_p=args.speed_perturb_p,
        speed_factors=speed_factors,
        mel_noise_std=args.mel_noise_std,
        mel_noise_p=args.mel_noise_p,
        spec_mask_passes=args.spec_mask_passes,
        gain_jitter=args.gain_jitter,
        gain_jitter_p=args.gain_jitter_p,
        pitch_shift_p=args.pitch_shift_p,
        pitch_semitones_max=args.pitch_semitones_max,
        pitch_n_fft=args.pitch_n_fft,
        apply_pitch_in_dataset=not pitch_on_gpu,
        reverb_p=args.reverb_p,
        reverb_mix_max=args.reverb_mix_max,
        band_limit_p=args.band_limit_p,
        lowpass_hz_min=args.lowpass_hz_min,
        lowpass_hz_max=args.lowpass_hz_max,
        wave_noise_p=args.wave_noise_p,
        wave_noise_snr_min=args.wave_noise_snr_min,
        wave_noise_snr_max=args.wave_noise_snr_max,
        preload_audio=bool(args.preload_audio),
    )
    dev_ds = BpeNumbersDataset(
        dr / "dev.csv",
        dr,
        tok_path,
        train=False,
        return_waveform=use_wave,
        utterance_cmvn=cmvn_on_cpu_mel,
        preload_audio=bool(args.preload_audio),
    )
    train_spk = set(train_ds.df["spk_id"].astype(str).unique())

    if args.no_augment:
        print("Train augment: OFF (--no-augment).")
    else:
        aug_mode = (
            "strong-ood" if args.aug_strong_ood else ("ood" if args.aug_ood else "default")
        )
        print(
            f"Train augment [{aug_mode}]: freq_mask={args.freq_mask} time_mask={args.time_mask} "
            f"spec_passes={args.spec_mask_passes} speed_p={args.speed_perturb_p} "
            f"gain={args.gain_jitter}@{args.gain_jitter_p} mel_std={args.mel_noise_std}@{args.mel_noise_p} "
            f"pitch_p={args.pitch_shift_p} pitch_max_st={args.pitch_semitones_max} "
            f"pitch_n_fft={args.pitch_n_fft} pitch_device="
            f"{'gpu' if pitch_on_gpu else ('cpu' if args.pitch_shift_p > 0 else 'off')} "
            f"label_aug_p={args.label_augment_p} "
            f"utt_cmvn={args.utterance_cmvn} reverb_p={args.reverb_p} band_limit_p={args.band_limit_p} "
            f"wav_noise_p={args.wave_noise_p} saliency_p={args.saliency_mask_p}"
        )

    collate_train = collate_bpe_wave if use_wave else collate_bpe
    dl_kw: dict = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_train,
        pin_memory=device.type == "cuda",
    )
    if args.num_workers > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = max(2, args.prefetch_factor)
        dl_kw["worker_init_fn"] = _dataloader_worker_init
    train_loader = DataLoader(train_ds, **dl_kw)

    feat: LogMelGpu | None = None
    if use_wave:
        feat = LogMelGpu(
            sample_rate=16_000,
            n_mels=80,
            freq_mask=train_ds.freq_mask,
            time_mask=train_ds.time_mask,
            mel_noise_std=train_ds.mel_noise_std,
            mel_noise_p=train_ds.mel_noise_p,
            spec_mask_passes=train_ds.spec_mask_passes,
            utterance_cmvn=args.utterance_cmvn,
        ).to(device)

    saliency_clf = None
    if saliency_ckpt_path is not None and float(args.saliency_mask_p) > 0.0:
        if not use_wave:
            raise SystemExit(
                "Saliency masking requires batched GPU log-mel: omit --no-gpu-mel and use CUDA."
            )
        saliency_clf, sal_meta = load_speaker_cnn(str(saliency_ckpt_path), device)
        cap = int(args.saliency_max_per_batch)
        cap_s = f" max_gradcam_per_batch={cap}" if cap > 0 else " max_gradcam_per_batch=∞"
        print(
            f"Saliency-driven mel mask (Grad-CAM speaker proxy): {saliency_ckpt_path} "
            f"n_classes={sal_meta.get('num_classes', '?')} p_apply={args.saliency_mask_p}{cap_s}"
        )

    multitask = args.lambda_digit > 0.0
    if multitask:
        model = FastConformerBpeDigitCTC(
            n_mels=80,
            d_model=args.d_model,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
            num_layers=args.num_layers,
            depthwise_conv_kernel_size=args.conv_kernel,
            dropout=args.dropout,
            num_tokens=num_tokens,
            coupled_heads=args.coupled_heads,
        ).to(device)
    else:
        model = FastConformerCTC(
            n_mels=80,
            d_model=args.d_model,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
            num_layers=args.num_layers,
            depthwise_conv_kernel_size=args.conv_kernel,
            dropout=args.dropout,
            num_tokens=num_tokens,
        ).to(device)

    if args.init_bpe_checkpoint:
        assert multitask
        _init_multitask_from_bpe_only_ckpt(
            model, Path(args.init_bpe_checkpoint), device, num_tokens, args
        )
    if args.resume_bpe_checkpoint:
        assert not multitask
        _load_resume_bpe_only_ckpt(
            model,
            Path(args.resume_bpe_checkpoint),
            device,
            num_tokens,
            blank_index,
            args,
        )

    n_params = count_parameters(model)
    print(f"Trainable parameters: {n_params:,} (cap {args.max_params:,})")
    if n_params > args.max_params:
        raise SystemExit(
            f"Model has {n_params:,} trainable parameters — over limit {args.max_params:,}. "
            "Lower --d-model, --num-layers, or --ffn-dim."
        )

    if use_wave:
        if args.num_workers > 0:
            pre = " RAM preload + " if args.preload_audio else " "
            print(
                f"Speed: batched GPU log-mel (LogMelGpu),{pre}"
                f"prefetch/worker={args.prefetch_factor}, "
                "fused AdamW (if available), WAV→soundfile when possible."
            )
        else:
            print(
                "Speed: GPU log-mel but num_workers=0 — no prefetch, sequential NFS; "
                "very slow. Use --num-workers 8 (default) without --no-gpu-mel."
            )
    else:
        msg = (
            f"Speed: CPU log-mel in workers (slower than GPU mel); prefetch/worker="
            f"{args.prefetch_factor if args.num_workers > 0 else 0}. "
            "Tip: drop --no-gpu-mel for ~10× faster steps if CUDA is free."
        )
        if args.num_workers <= 0:
            msg += " Add --num-workers 6+."
        print(msg)
    if multitask:
        coup = " coupled heads (BPE↔digit context)" if args.coupled_heads else ""
        print(
            f"Multi-task B: BPE CTC + digit CTC, lambda_digit={args.lambda_digit}{coup}. "
            "Dev metric / best checkpoint: digit-head greedy (no RU phrase parse)."
        )
    else:
        print("BPE-only model (--lambda-digit 0); dev metric via BPE greedy + RU parser.")

    if device.type == "cuda" and args.compile:
        # Encoder uses ConformerCompileSafe (no lengths.max().item()); compile is optional.
        os.environ.setdefault("TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS", "1")
        print("torch.compile: mode=reduce-overhead (--compile).")
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    ctc_bpe = nn.CTCLoss(blank=blank_index, zero_infinity=True)
    ctc_digit = (
        nn.CTCLoss(blank=DigitCTC.BLANK, zero_infinity=True) if multitask else None
    )
    try:
        opt = AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=device.type == "cuda",
        )
    except (TypeError, RuntimeError):
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-6)
    scaler = torch_amp.GradScaler(device.type, enabled=device.type == "cuda")

    best_hmean = float("inf")
    best_path = ckpt_dir / "best_conformer_bpe.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        if feat is not None:
            feat.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        opt.zero_grad(set_to_none=True)
        step_i = 0
        for batch in pbar:
            if use_wave and feat is not None:
                wavs, targets, wav_lens, tgt_lens, digit_t, digit_tl = batch
                wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
                targets = targets.to(device, non_blocking=True)
                wav_lens = wav_lens.to(device, non_blocking=True)
                tgt_lens = tgt_lens.to(device, non_blocking=True)
                digit_t = digit_t.to(device, non_blocking=True)
                digit_tl = digit_tl.to(device, non_blocking=True)
                with torch_amp.autocast(device_type=device.type, enabled=False):
                    if pitch_on_gpu:
                        wavs = apply_pitch_shift_gpu(
                            wavs,
                            wav_lens,
                            sample_rate=16_000,
                            p=args.pitch_shift_p,
                            semitones_max=args.pitch_semitones_max,
                            n_fft=args.pitch_n_fft,
                            training=True,
                        )
                    if saliency_clf is not None:
                        mels = feat.encode_log_mel(wavs)
                        t_cap = mels.size(-1)
                        mel_lens = wav_lengths_to_mel_lengths(wav_lens).clamp(max=t_cap)
                        smax = int(args.saliency_max_per_batch)
                        mels = apply_speaker_saliency_mask_batch(
                            mels,
                            mel_lens,
                            saliency_clf,
                            float(args.saliency_mask_p),
                            training=True,
                            max_per_batch=smax if smax > 0 else None,
                        )
                        mels = feat.spec_augment_training(mels)
                    else:
                        mels = feat(wavs)
                mel_lens = wav_lengths_to_mel_lengths(wav_lens).clamp(max=mels.size(-1))
            else:
                mels, targets, mel_lens, tgt_lens, digit_t, digit_tl = batch
                mels = mels.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                mel_lens = mel_lens.to(device, non_blocking=True)
                tgt_lens = tgt_lens.to(device, non_blocking=True)
                digit_t = digit_t.to(device, non_blocking=True)
                digit_tl = digit_tl.to(device, non_blocking=True)

            with torch_amp.autocast(
                device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
            ):
                if multitask:
                    assert ctc_digit is not None
                    logits_bpe, logits_digit, enc_lens = model(mels, mel_lens)
                    logp_b = torch.log_softmax(logits_bpe, dim=-1).transpose(0, 1)
                    logp_d = torch.log_softmax(logits_digit, dim=-1).transpose(0, 1)
                    loss_b = ctc_bpe(logp_b, targets, enc_lens, tgt_lens)
                    loss_d = ctc_digit(logp_d, digit_t, enc_lens, digit_tl)
                    loss = loss_b + args.lambda_digit * loss_d
                else:
                    logits, enc_lens = model(mels, mel_lens)
                    logp = torch.log_softmax(logits, dim=-1).transpose(0, 1)
                    loss = ctc_bpe(logp, targets, enc_lens, tgt_lens)

            loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()
            step_i += 1
            if step_i % args.grad_accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            if multitask:
                pbar.set_postfix(
                    loss=f"{float(loss.detach().cpu()):.3f}",
                    Lb=f"{float(loss_b.detach().cpu()):.2f}",
                    Ld=f"{float(loss_d.detach().cpu()):.2f}",
                )
            else:
                pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.3f}")
        if step_i % args.grad_accum != 0:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        sched.step()
        ev_period = max(1, int(args.eval_every))
        run_eval = (epoch % ev_period == 0) or (epoch == args.epochs)
        if run_eval:
            print("  dev eval…", flush=True)
            mi, mo, hmean = eval_dev_digits(
                model,
                device,
                dev_ds,
                train_spk,
                tokenizer,
                blank_index,
                batch_size=min(64, args.batch_size),
                feat=feat,
                use_wave=use_wave,
            )
            label = "digit-head" if multitask else "bpe+RU-parser"
            print(
                f"dev ({label}) inD={mi*100:.2f}% ooD={mo*100:.2f}% harmonic={hmean*100:.2f}%"
            )
        else:
            mi = mo = hmean = float("nan")
            print(
                f"  skip dev eval (--eval-every {ev_period}; last/best unchanged this epoch)",
                flush=True,
            )
        payload = {
            "model": _state_dict_for_save(model),
            "tokenizer_path": str(tok_path.resolve()),
            "num_tokens": num_tokens,
            "blank_index": blank_index,
            "multitask": multitask,
            "coupled_heads": bool(args.coupled_heads) if multitask else False,
            "init_bpe_checkpoint": str(Path(args.init_bpe_checkpoint).resolve())
            if args.init_bpe_checkpoint
            else None,
            "resume_bpe_checkpoint": str(Path(args.resume_bpe_checkpoint).resolve())
            if args.resume_bpe_checkpoint
            else None,
            "train_no_augment": bool(args.no_augment),
            "train_aug_mode": (
                "off"
                if args.no_augment
                else ("strong-ood" if args.aug_strong_ood else ("ood" if args.aug_ood else "default"))
            ),
            "train_pitch_device": (
                "off"
                if args.no_augment or args.pitch_shift_p <= 0
                else ("gpu" if pitch_on_gpu else "cpu")
            ),
            "utterance_cmvn": bool(args.utterance_cmvn),
            "reverb_p": float(args.reverb_p),
            "band_limit_p": float(args.band_limit_p),
            "wave_noise_p": float(args.wave_noise_p),
            "saliency_speaker_ckpt": str(saliency_ckpt_path.resolve())
            if saliency_ckpt_path is not None
            else None,
            "saliency_mask_p": float(args.saliency_mask_p),
            "saliency_max_per_batch": int(args.saliency_max_per_batch),
            "preload_audio": bool(args.preload_audio),
            "lambda_digit": float(args.lambda_digit) if multitask else 0.0,
            "digit_blank_index": DigitCTC.BLANK if multitask else None,
            "d_model": args.d_model,
            "ffn_dim": args.ffn_dim,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "conv_kernel": args.conv_kernel,
            "dropout": args.dropout,
            "epoch": epoch,
            "n_params": n_params,
            "dev_hmean_cer": hmean,
        }
        if run_eval and hmean < best_hmean:
            best_hmean = hmean
            torch.save(payload, best_path)
            print(f"  saved {best_path}")
        torch.save(payload | {"last": True}, ckpt_dir / "last_conformer_bpe.pt")

    print(f"Best harmonic dev digit CER: {best_hmean*100:.2f}% -> {best_path}")


if __name__ == "__main__":
    main()
