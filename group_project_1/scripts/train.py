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
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from russian_numbers.config import data_root
from russian_numbers.dataset import NumbersAudioDataset, collate_fn
from russian_numbers.metrics import competition_score
from russian_numbers.model import DigitCTC, count_parameters


def batch_encoder_lengths(mel_lens: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [DigitCTC.mel_frames_to_encoder_frames(int(x)) for x in mel_lens.tolist()],
        device=mel_lens.device,
        dtype=torch.long,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--batch-size", type=int, default=40)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/checkpoints",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def _eval_full_dataset(
    model: nn.Module,
    device: torch.device,
    ds: NumbersAudioDataset,
    train_spk: set[str],
) -> tuple[float, float, float]:
    model.eval()
    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    refs: list[str] = []
    hyps: list[str] = []
    ind_flags: list[bool] = []
    for batch in loader:
        mels, _, mel_lens, _ = batch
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
    for i in range(len(ds)):
        row = ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)
    mi, mo, hmean, _ = competition_score(refs, hyps, ind_flags)
    return mi, mo, hmean


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    dr = Path(args.data_root or data_root())
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = NumbersAudioDataset(dr / "train.csv", dr, train=True)
    dev_ds = NumbersAudioDataset(dr / "dev.csv", dr, train=False)
    train_spk = set(train_ds.df["spk_id"].astype(str).unique())

    dl_kw: dict = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    if args.num_workers > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, **dl_kw)

    model = DigitCTC().to(device)
    n_params = count_parameters(model)
    print(f"Trainable parameters: {n_params:,} (limit 5,000,000)")
    if n_params > 5_000_000:
        raise SystemExit("Model exceeds 5M parameter competition limit.")

    ctc = nn.CTCLoss(blank=DigitCTC.BLANK, zero_infinity=True)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_hmean = float("inf")
    best_path = ckpt_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        ntok = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for mels, targets, mel_lens, tgt_lens in pbar:
            mels = mels.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            mel_lens = mel_lens.to(device, non_blocking=True)
            tgt_lens = tgt_lens.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(mels)
            logp = torch.log_softmax(logits, dim=-1).transpose(0, 1)
            enc_lens = batch_encoder_lengths(mel_lens)
            loss = ctc(logp, targets, enc_lens, tgt_lens)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()) * mels.size(0)
            ntok += mels.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()
        mi, mo, hmean = _eval_full_dataset(model, device, dev_ds, train_spk)
        print(
            f"dev CER inD={mi*100:.2f}% ooD={mo*100:.2f}% "
            f"harmonic={hmean*100:.2f}%"
        )
        if hmean < best_hmean:
            best_hmean = hmean
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "dev_hmean_cer": hmean,
                    "dev_ind_cer": mi,
                    "dev_ood_cer": mo,
                    "n_params": n_params,
                },
                best_path,
            )
            print(f"  saved {best_path}")
        torch.save(
            {"model": model.state_dict(), "epoch": epoch, "n_params": n_params},
            ckpt_dir / "last.pt",
        )

    print(f"Best harmonic dev CER: {best_hmean*100:.2f}% -> {best_path}")


if __name__ == "__main__":
    main()
