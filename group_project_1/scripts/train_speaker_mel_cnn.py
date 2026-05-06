#!/usr/bin/env python3
"""Train a small log-mel CNN for speaker-id (train.csv spk_*); used for Grad-CAM saliency masking."""
from __future__ import annotations

import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import torch.nn as nn
from torch import amp as torch_amp
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from russian_numbers.audio import build_mel_transform, build_resampler, waveform_to_log_mel
from russian_numbers.config import data_root
from russian_numbers.dataset import torchaudio_load_mono
from russian_numbers.feat_gpu import LogMelGpu, pad_wave_batch
from russian_numbers.speaker_saliency_mask import MelSpkIdCNN


def _dataloader_worker_init(_worker_id: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)


class SpkMelDataset(Dataset):
    def __init__(
        self,
        csv_path: Path | None,
        data_root: Path,
        spk2idx: dict[str, int],
        target_sr: int = 16_000,
        dataframe: pd.DataFrame | None = None,
        *,
        return_waveform: bool = False,
        preload_audio: bool = False,
        preload_workers: int = 32,
    ):
        if dataframe is not None:
            self.df = dataframe.reset_index(drop=True)
        else:
            if csv_path is None:
                raise ValueError("SpkMelDataset needs csv_path or dataframe")
            self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.spk2idx = spk2idx
        self.target_sr = target_sr
        self.return_waveform = bool(return_waveform)
        self.mel = None if return_waveform else build_mel_transform(target_sr, 80)
        self._resamplers: dict[tuple[int, int], torch.nn.Module | None] = {}
        self._resample_lock = threading.Lock()
        self._preload_workers = max(1, int(preload_workers))
        self._audio_cache: list[torch.Tensor] | None = None
        if preload_audio:
            self._build_audio_cache()

    def _load_wav_idx(self, idx: int) -> torch.Tensor:
        row = self.df.iloc[idx]
        path = self.data_root / row["filename"]
        wav, file_sr = torchaudio_load_mono(path)
        sr = int(file_sr)
        rs = self._rs(sr, self.target_sr)
        if rs is not None:
            wav = rs(wav)
        return wav.contiguous().float()

    def _build_audio_cache(self) -> None:
        n = len(self.df)
        nw = min(n, self._preload_workers)
        print(f"preload_speaker_wav: loading {n} clips with {nw} threads…", flush=True)
        with ThreadPoolExecutor(max_workers=nw) as ex:
            self._audio_cache = list(
                tqdm(
                    ex.map(self._load_wav_idx, range(n)),
                    total=n,
                    desc="preload_speaker_wav",
                    unit="utt",
                    mininterval=0.5,
                )
            )
        nbytes = sum(x.numel() * x.element_size() for x in self._audio_cache)
        print(f"preload_speaker_wav: done, ~{nbytes / (1024**3):.2f} GiB RAM", flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def _rs(self, src: int, dst: int) -> torch.nn.Module | None:
        key = (src, dst)
        with self._resample_lock:
            if key not in self._resamplers:
                self._resamplers[key] = build_resampler(src, dst)
            return self._resamplers[key]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[i]
        spk = str(row["spk_id"])
        if spk not in self.spk2idx:
            raise KeyError(f"Unknown spk_id {spk!r} — use train.csv only.")
        y = self.spk2idx[spk]
        if self._audio_cache is not None:
            wav = self._audio_cache[i]
        else:
            path = self.data_root / row["filename"]
            wav, file_sr = torchaudio_load_mono(path)
            sr = int(file_sr)
            rs = self._rs(sr, self.target_sr)
            if rs is not None:
                wav = rs(wav)
            wav = wav.contiguous().float()
        if self.return_waveform:
            return wav, y
        assert self.mel is not None
        log_mel = waveform_to_log_mel(wav, self.target_sr, self.target_sr, self.mel, None)
        return log_mel.squeeze(0), y


def collate_spk(
    batch: list[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    mels = [b[0] for b in batch]
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    max_t = max(m.size(1) for m in mels)
    f = mels[0].size(0)
    padded = torch.zeros(len(batch), f, max_t, dtype=mels[0].dtype)
    for i, m in enumerate(mels):
        padded[i, :, : m.size(1)] = m
    return padded, ys


def collate_spk_wave(
    batch: list[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    waves = [b[0] for b in batch]
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    padded, _ = pad_wave_batch(waves)
    return padded, ys


@torch.no_grad()
def _state_dict_cpu_clone(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def eval_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ce: nn.Module,
    feat: LogMelGpu | None = None,
) -> tuple[float, float, int]:
    """Returns (loss_mean, accuracy, num_samples)."""
    model.eval()
    if feat is not None:
        feat.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        if feat is not None:
            wavs, y = batch
            wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
            y = y.to(device, non_blocking=True)
            with torch_amp.autocast(device_type=device.type, enabled=False):
                x = feat.encode_log_mel(wavs)
            x_in = x.unsqueeze(1)
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_in = x.unsqueeze(1)
        with torch_amp.autocast(
            device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
        ):
            logits, _ = model(x_in)
            loss = ce(logits, y)
        bs = int(y.size(0))
        tot_loss += float(loss.item()) * bs
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().item())
        n += bs
    acc = correct / max(n, 1)
    loss_m = tot_loss / max(n, 1)
    return loss_m, acc, n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers. With --preload-audio or local SSD, 8–16 is fine; on NFS without preload, 0 avoids stalls.",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=12,
        help="Per-worker prefetch when num_workers>0.",
    )
    p.add_argument(
        "--no-gpu-mel",
        action="store_true",
        help="CPU log-mel per sample (slow). Default on CUDA: batched LogMelGpu on GPU like ASR.",
    )
    p.add_argument(
        "--preload-audio",
        action="store_true",
        help="Cache resampled 16 kHz waveforms in RAM (train + dev). Removes repeated disk/NFS reads each epoch.",
    )
    p.add_argument(
        "--no-preload-audio",
        action="store_true",
        help="Disable RAM preload, including the default preload on CUDA when using GPU mel.",
    )
    p.add_argument(
        "--preload-workers",
        type=int,
        default=0,
        help="Threads for parallel preload (0=auto, env SPEAKER_PRELOAD_WORKERS overrides). Helps slow NFS.",
    )
    p.add_argument(
        "--fast-gpu",
        action="store_true",
        help="Preset: --preload-audio, high num_workers/prefetch. Overrides --num-workers for throughput.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out",
        type=str,
        default=str(
            ROOT / "outputs" / "speaker_mel_cnn" / "speaker_mel_cnn_best.pt"
        ),
    )
    p.add_argument(
        "--dev-csv",
        type=str,
        default="dev.csv",
        help="Dev table under data-root; accuracy only on rows whose spk_id appears in train.",
    )
    p.add_argument(
        "--no-dev",
        action="store_true",
        help="Skip dev validation (not recommended).",
    )
    p.add_argument(
        "--save-last",
        type=str,
        default=None,
        help=(
            "Optional path to save **last-epoch** weights (for debugging). "
            "The main --out file is always **best dev_in_acc** when dev is used, else last epoch."
        ),
    )
    args = p.parse_args()
    if args.fast_gpu:
        args.preload_audio = True
        cpu_c = os.cpu_count() or 16
        args.num_workers = min(32, max(12, cpu_c - 2))
        args.prefetch_factor = max(int(args.prefetch_factor), 16)
        print(
            f"fast-gpu: preload + num_workers={args.num_workers}, prefetch={args.prefetch_factor}",
            flush=True,
        )

    dr = Path(args.data_root or data_root())
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_mel = device.type == "cuda" and not args.no_gpu_mel
    if args.no_preload_audio:
        args.preload_audio = False
    elif use_gpu_mel and not args.preload_audio:
        args.preload_audio = True
        print(
            "CUDA: enabling --preload-audio by default (avoids sequential NFS reads with GPU mel). "
            "Pass --no-preload-audio if RAM is tight.",
            flush=True,
        )

    pw = int(args.preload_workers)
    if pw <= 0:
        env_pw = os.environ.get("SPEAKER_PRELOAD_WORKERS")
        if env_pw is not None and env_pw.strip():
            pw = max(1, int(env_pw))
        else:
            cpu_c = os.cpu_count() or 16
            pw = min(64, max(8, cpu_c * 2))

    train_df = pd.read_csv(dr / "train.csv")
    speakers = sorted(train_df["spk_id"].astype(str).unique())
    spk2idx = {s: i for i, s in enumerate(speakers)}
    idx2spk = speakers
    print(f"Classes ({len(speakers)}): {speakers}")

    train_spk_set = set(spk2idx.keys())
    ds = SpkMelDataset(
        dr / "train.csv",
        dr,
        spk2idx,
        return_waveform=use_gpu_mel,
        preload_audio=bool(args.preload_audio),
        preload_workers=pw,
    )
    collate_train = collate_spk_wave if use_gpu_mel else collate_spk
    dl_kw: dict = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_train,
        pin_memory=device.type == "cuda",
    )
    if args.num_workers > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = max(2, int(args.prefetch_factor))
        dl_kw["worker_init_fn"] = _dataloader_worker_init
    dl = DataLoader(ds, **dl_kw)

    dl_dev: DataLoader | None = None
    dev_ind_n = 0
    dev_ood_n = 0
    if not args.no_dev:
        dev_path = dr / args.dev_csv
        if not dev_path.is_file():
            raise SystemExit(f"Dev CSV not found: {dev_path} (use --dev-csv or --no-dev)")
        dev_df = pd.read_csv(dev_path)
        spk_col = dev_df["spk_id"].astype(str)
        dev_ind_df = dev_df[spk_col.isin(train_spk_set)].reset_index(drop=True)
        dev_ind_n = len(dev_ind_df)
        dev_ood_n = int(len(dev_df) - dev_ind_n)
        print(
            f"Dev {dev_path.name}: in-train-speakers={dev_ind_n} (labeled acc), "
            f"ooD-speakers={dev_ood_n} (no gold class for this CNN)"
        )
        if dev_ind_n > 0:
            ds_dev = SpkMelDataset(
                None,
                dr,
                spk2idx,
                dataframe=dev_ind_df,
                return_waveform=use_gpu_mel,
                preload_audio=bool(args.preload_audio),
                preload_workers=pw,
            )
            dl_dev_kw = {**dl_kw, "shuffle": False}
            dl_dev = DataLoader(ds_dev, **dl_dev_kw)
        else:
            print("  Warning: no dev rows with train spk_id — dev accuracy disabled.")

    feat: LogMelGpu | None = None
    if use_gpu_mel:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        feat = LogMelGpu(
            sample_rate=16_000,
            n_mels=80,
            freq_mask=0,
            time_mask=0,
            mel_noise_std=0.0,
            mel_noise_p=0.0,
            spec_mask_passes=1,
            utterance_cmvn=False,
        ).to(device)
        feat.eval()
        print("Speaker CNN: batched GPU log-mel (same stack as ASR; no SpecAug).", flush=True)
    else:
        print("Speaker CNN: CPU log-mel per sample.", flush=True)

    model = MelSpkIdCNN(n_mels=80, num_classes=len(speakers)).to(device)
    try:
        opt = AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=device.type == "cuda",
        )
    except (TypeError, RuntimeError):
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ce = nn.CrossEntropyLoss()

    best_dev_acc = -1.0
    best_epoch = 0
    best_state_cpu: dict[str, torch.Tensor] | None = None
    last_state_cpu: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in tqdm(dl, desc=f"epoch {epoch}/{args.epochs}"):
            if feat is not None:
                wavs, y = batch
                wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
                y = y.to(device, non_blocking=True)
                with torch_amp.autocast(device_type=device.type, enabled=False):
                    x_in = feat.encode_log_mel(wavs).unsqueeze(1)
            else:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                x_in = x.unsqueeze(1)
            with torch_amp.autocast(
                device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
            ):
                logits, _ = model(x_in)
                loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * int(y.size(0))
            n += int(y.size(0))
        train_loss = tot / max(n, 1)
        msg = f"  train_loss={train_loss:.4f}"
        if dl_dev is not None:
            dv_loss, dv_acc, _ = eval_accuracy(model, dl_dev, device, ce, feat)
            msg += f" | dev_in_loss={dv_loss:.4f} dev_in_acc={dv_acc * 100:.2f}%"
            if float(dv_acc) > best_dev_acc:
                best_dev_acc = float(dv_acc)
                best_epoch = epoch
                best_state_cpu = _state_dict_cpu_clone(model)
                msg += " *best*"
        print(msg)

    last_state_cpu = _state_dict_cpu_clone(model)

    if best_state_cpu is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
        selection = "best_dev_in_acc"
        print(
            f"Using best dev checkpoint: epoch={best_epoch}/{args.epochs} "
            f"dev_in_acc={best_dev_acc * 100:.2f}%"
        )
    else:
        selection = "last_epoch"
        print("No dev selection — saving last epoch weights.")

    _, train_acc, _ = eval_accuracy(model, dl, device, ce, feat)
    print(f"Train accuracy (at saved weights): {train_acc * 100:.2f}%")
    dev_acc: float | None = None
    if dl_dev is not None:
        _, dev_acc, _ = eval_accuracy(model, dl_dev, device, ce, feat)
        print(f"Dev (in-train spk only) at saved weights: {dev_acc * 100:.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "spk2idx": spk2idx,
        "idx2spk": idx2spk,
        "num_classes": len(speakers),
        "n_mels": 80,
        "train_acc": float(train_acc),
        "dev_in_acc": float(dev_acc) if dev_acc is not None else None,
        "dev_in_domain_n": dev_ind_n,
        "dev_ood_n": dev_ood_n,
        "checkpoint_selection": selection,
        "best_dev_acc": float(best_dev_acc) if dl_dev is not None else None,
        "best_epoch": int(best_epoch) if dl_dev is not None else None,
    }
    torch.save(payload, out_path)
    print(f"Saved {out_path} ({selection})")

    if args.save_last and last_state_cpu is not None:
        last_path = Path(args.save_last)
        last_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload | {"model": last_state_cpu, "checkpoint_selection": "last_epoch"}, last_path)
        print(f"Saved last epoch: {last_path}")


if __name__ == "__main__":
    main()
