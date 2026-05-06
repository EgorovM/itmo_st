#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from russian_numbers.config import data_root
from russian_numbers.dataset import NumbersTestDataset, collate_test
from russian_numbers.model import DigitCTC


def batch_encoder_lengths(mel_lens: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [DigitCTC.mel_frames_to_encoder_frames(int(x)) for x in mel_lens.tolist()],
        device=mel_lens.device,
        dtype=torch.long,
    )


def hyp_to_int(hyp: str) -> int:
    if not hyp or not hyp.isdigit():
        return 1000
    v = int(hyp)
    if v < 1:
        return 1000
    if v > 9_999_999:
        return 9_999_999
    return v


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--out", type=str, default="submission.csv")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = NumbersTestDataset(dr / "test.csv", dr)
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_test,
    )

    model = DigitCTC().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows: list[tuple[str, int]] = []
    for mels, mel_lens, names in loader:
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
            hyp = "".join(chars)
            rows.append((names[b], hyp_to_int(hyp)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["filename", "transcription"])
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
