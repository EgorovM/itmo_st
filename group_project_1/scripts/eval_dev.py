#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from russian_numbers.config import data_root
from russian_numbers.dataset import NumbersAudioDataset, collate_fn
from russian_numbers.metrics import competition_score
from russian_numbers.model import DigitCTC


def batch_encoder_lengths(mel_lens: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [DigitCTC.mel_frames_to_encoder_frames(int(x)) for x in mel_lens.tolist()],
        device=mel_lens.device,
        dtype=torch.long,
    )


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = NumbersAudioDataset(dr / "train.csv", dr, train=False).df
    train_spk = set(train_df["spk_id"].astype(str).unique())

    dev_ds = NumbersAudioDataset(dr / "dev.csv", dr, train=False)
    loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    model = DigitCTC().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    refs: list[str] = []
    hyps: list[str] = []
    ind_flags: list[bool] = []

    for mels, _, mel_lens, _ in loader:
        mels = mels.to(device)
        enc_lens = batch_encoder_lengths(mel_lens.to(device))
        logits = model(mels)
        logp = torch.log_softmax(logits, dim=-1).transpose(0, 1)
        pred = logp.argmax(dim=-1)
        T, B = pred.shape
        blank = DigitCTC.BLANK
        for b in range(mels.size(0)):
            chars: list[str] = []
            prev = -1
            max_t = int(enc_lens[b].item())
            for t in range(min(T, max_t)):
                p = int(pred[t, b].item())
                if p != blank and p != prev:
                    chars.append(DigitCTC.DIGITS[p])
                prev = p
            hyps.append("".join(chars))

    for i in range(len(dev_ds)):
        row = dev_ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)

    mi, mo, hmean, macro = competition_score(refs, hyps, ind_flags)
    print(f"dev CER inD:  {mi*100:.4f}%")
    print(f"dev CER ooD:  {mo*100:.4f}%")
    print(f"harmonic mean: {hmean*100:.4f}%")
    print(f"macro avg:     {macro*100:.4f}%")


if __name__ == "__main__":
    main()
