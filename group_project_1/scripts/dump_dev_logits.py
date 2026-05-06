#!/usr/bin/env python3
"""
One forward pass over dev.csv: save BPE CTC logits for fast offline decode sweeps
(beam/nbest/alpha/beta) via scripts/grid_decode_dev.py.

Optional TTA: --tta-speeds 0.96,1.0,1.04 (per-utterance multi-speed, align-mean logits).
BPE-only checkpoints only (multitask not supported here).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", message=".*StreamingMediaDecoder.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torchcodec.*", category=UserWarning)

import torch
from torch import amp as torch_amp
from torch.utils.data import DataLoader

from russian_numbers.config import data_root
from russian_numbers.conformer_am import FastConformerCTC
from russian_numbers.dataset_bpe import BpeNumbersDataset, collate_bpe, collate_bpe_wave
from russian_numbers.feat_gpu import LogMelGpu, wav_lengths_to_mel_lengths
from russian_numbers.tta import forward_bpe_tta_logits, parse_speed_list


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out", type=str, required=True, help="Output .pt (logits list + meta)")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-gpu-mel", action="store_true")
    p.add_argument(
        "--tta-speeds",
        type=str,
        default="",
        help="Comma speeds, e.g. 0.96,1.0,1.04. Empty = single forward at speed 1.0.",
    )
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_wave = device.type == "cuda" and not args.no_gpu_mel
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    multitask = bool(ckpt.get("multitask", False)) or any(
        k.startswith("head_digit.") for k in ckpt["model"]
    )
    if multitask:
        raise SystemExit("dump_dev_logits supports BPE-only checkpoints; use a --lambda-digit 0 model.")

    tok_path = Path(ckpt["tokenizer_path"])
    num_tokens = int(ckpt["num_tokens"])
    blank_index = int(ckpt["blank_index"])

    model = FastConformerCTC(
        n_mels=80,
        d_model=int(ckpt["d_model"]),
        num_heads=int(ckpt["num_heads"]),
        ffn_dim=int(ckpt["ffn_dim"]),
        num_layers=int(ckpt["num_layers"]),
        depthwise_conv_kernel_size=int(ckpt["conv_kernel"]),
        dropout=float(ckpt.get("dropout", 0.1)),
        num_tokens=num_tokens,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    utt_cmvn = bool(ckpt.get("utterance_cmvn", False))
    feat: LogMelGpu | None = None
    if use_wave:
        feat = LogMelGpu(
            sample_rate=16_000,
            n_mels=80,
            freq_mask=0,
            time_mask=0,
            utterance_cmvn=utt_cmvn,
        ).to(device)
        feat.eval()

    train_df = BpeNumbersDataset(dr / "train.csv", dr, tok_path, train=False).df
    train_spk = set(train_df["spk_id"].astype(str).unique())
    dev_ds = BpeNumbersDataset(
        dr / "dev.csv",
        dr,
        tok_path,
        train=False,
        return_waveform=use_wave,
        utterance_cmvn=utt_cmvn and not use_wave,
    )
    loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_bpe_wave if use_wave else collate_bpe,
        pin_memory=device.type == "cuda" and args.num_workers > 0,
    )

    tta_speeds: tuple[float, ...] | None = None
    if args.tta_speeds.strip():
        tta_speeds = parse_speed_list(args.tta_speeds)
        if not use_wave or feat is None:
            raise SystemExit("--tta-speeds requires GPU batched log-mel (omit --no-gpu-mel, use CUDA).")

    logits_list: list[torch.Tensor] = []

    for batch in loader:
        if use_wave and feat is not None:
            wavs, _, wav_lens, _, _, _ = batch
            wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
            wav_lens = wav_lens.to(device, non_blocking=True)
            if tta_speeds:
                logits_bpe, enc_lens = forward_bpe_tta_logits(
                    model, feat, wavs, wav_lens, tta_speeds, device
                )
            else:
                with torch_amp.autocast(device_type=device.type, enabled=False):
                    mels = feat(wavs)
                mel_lens = wav_lengths_to_mel_lengths(wav_lens).clamp(max=mels.size(-1))
                with torch_amp.autocast(
                    device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
                ):
                    logits_bpe, enc_lens = model(mels, mel_lens)
        else:
            mels, _, mel_lens, _, _, _ = batch
            mels = mels.to(device, non_blocking=True)
            mel_lens = mel_lens.to(device, non_blocking=True)
            if tta_speeds:
                raise SystemExit("--tta-speeds needs waveform path (GPU mel).")
            with torch_amp.autocast(
                device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
            ):
                logits_bpe, enc_lens = model(mels, mel_lens)

        for b in range(logits_bpe.size(0)):
            t = int(enc_lens[b].item())
            logits_list.append(logits_bpe[b, :t].float().cpu())

    refs: list[str] = []
    ind_flags: list[bool] = []
    for i in range(len(dev_ds)):
        row = dev_ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)

    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "tokenizer_path": str(tok_path.resolve()),
        "num_tokens": num_tokens,
        "blank_index": blank_index,
        "logits_list": logits_list,
        "refs": refs,
        "ind_flags": ind_flags,
        "tta_speeds": ",".join(str(s) for s in tta_speeds) if tta_speeds else None,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved {len(logits_list)} utterances to {out_path.resolve()}")


if __name__ == "__main__":
    main()
