#!/usr/bin/env python3
"""
Systematic dev error report: CER, trailing-zero bias, anagram (wrong order),
edit breakdown, categories, optional CSV/JSON export.

  # From checkpoint (same decode modes as eval_conformer_bpe.py):
  uv run python scripts/analyze_dev_errors.py --checkpoint outputs/.../best.pt

  # From a CSV of predictions (filename + digit string hyp):
  uv run python scripts/analyze_dev_errors.py \\
      --pred-csv path/to/dev_hyps.csv --hyp-col hypothesis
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

import pandas as pd
import torch
from torch import amp as torch_amp
from torch.utils.data import DataLoader

from russian_numbers.bpe_tokenizer import load_bpe_tokenizer
from russian_numbers.config import data_root
from russian_numbers.conformer_am import (
    FastConformerBpeDigitCTC,
    FastConformerCTC,
    multitask_coupled_heads_from_ckpt,
)
from russian_numbers.ctc_beam import (
    build_pyctc_decoder,
    decode_batch_beam,
    decode_batch_greedy,
    decode_batch_greedy_digits,
    hyps_to_digit_strings,
)
from russian_numbers.dataset_bpe import BpeNumbersDataset, collate_bpe, collate_bpe_wave
from russian_numbers.error_analysis import (
    aggregate_substitutions,
    build_error_table,
    print_report,
    save_artifacts,
    summarize,
)
from russian_numbers.feat_gpu import LogMelGpu, wav_lengths_to_mel_lengths


def _load_preds_csv(
    dev_csv: Path,
    data_root: Path,
    pred_csv: Path,
    hyp_col: str,
) -> tuple[list[str], list[str], list[str], list[bool]]:
    dev = pd.read_csv(dev_csv)
    pr = pd.read_csv(pred_csv)
    if "filename" not in pr.columns or hyp_col not in pr.columns:
        raise SystemExit(f"--pred-csv must contain 'filename' and '{hyp_col}'")
    pr = pr.drop_duplicates(subset=["filename"], keep="first")
    m = dev.merge(pr[["filename", hyp_col]], on="filename", how="left")
    if m[hyp_col].isna().any():
        bad = m.loc[m[hyp_col].isna(), "filename"].head(5).tolist()
        raise SystemExit(f"Missing predictions for some dev files (e.g. {bad})")
    train_df = pd.read_csv(data_root / "train.csv")
    train_spk = set(train_df["spk_id"].astype(str).unique())
    filenames: list[str] = []
    refs: list[str] = []
    hyps: list[str] = []
    flags: list[bool] = []
    for _, row in m.iterrows():
        filenames.append(str(row["filename"]))
        refs.append(str(int(row["transcription"])))
        hy = row[hyp_col]
        hyps.append(str(int(hy)) if str(hy).isdigit() else str(hy).strip())
        flags.append(str(row["spk_id"]) in train_spk)
    return filenames, refs, hyps, flags


@torch.no_grad()
def _decode_dev(
    args: argparse.Namespace,
    dr: Path,
    device: torch.device,
) -> tuple[list[str], list[str], list[str], list[bool]]:
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tok_path = Path(ckpt["tokenizer_path"])
    tokenizer = load_bpe_tokenizer(tok_path)
    num_tokens = int(ckpt["num_tokens"])
    blank_index = int(ckpt["blank_index"])
    multitask = bool(ckpt.get("multitask", False)) or any(
        k.startswith("head_digit.") for k in ckpt["model"]
    )
    if args.decode == "auto":
        use_digit_decode = multitask
    elif args.decode == "digits":
        use_digit_decode = True
    else:
        use_digit_decode = False

    if use_digit_decode and not multitask:
        raise SystemExit("Digit decode needs multi-task ckpt or use --decode bpe.")
    if args.beam and use_digit_decode:
        raise SystemExit("Beam is BPE-only; use --decode bpe --beam.")

    use_wave = device.type == "cuda" and not args.no_gpu_mel
    if multitask:
        model = FastConformerBpeDigitCTC(
            n_mels=80,
            d_model=int(ckpt["d_model"]),
            num_heads=int(ckpt["num_heads"]),
            ffn_dim=int(ckpt["ffn_dim"]),
            num_layers=int(ckpt["num_layers"]),
            depthwise_conv_kernel_size=int(ckpt["conv_kernel"]),
            dropout=float(ckpt.get("dropout", 0.1)),
            num_tokens=num_tokens,
            coupled_heads=multitask_coupled_heads_from_ckpt(ckpt),
        ).to(device)
    else:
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
    nw = args.num_workers
    loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        collate_fn=collate_bpe_wave if use_wave else collate_bpe,
        pin_memory=device.type == "cuda" and nw > 0,
    )

    decoder = None
    if args.beam:
        decoder = build_pyctc_decoder(
            tokenizer, args.kenlm, alpha=args.alpha, beta=args.beta
        )

    hyps_digit: list[str] = []

    for batch in loader:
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
        with torch_amp.autocast(
            device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
        ):
            if multitask:
                logits_bpe, logits_digit, enc_lens = model(mels, mel_lens)
            else:
                logits_bpe, enc_lens = model(mels, mel_lens)
        if use_digit_decode:
            hyps_digit.extend(decode_batch_greedy_digits(logits_digit, enc_lens))
        elif decoder is not None:
            hyps_ru = decode_batch_beam(
                decoder,
                logits_bpe,
                enc_lens,
                tokenizer=tokenizer,
                tokenizer_path=tok_path,
                beam_width=args.beam_width,
                nbest_rerank_parse=args.nbest_rerank_parse,
            )
            hyps_digit.extend(hyps_to_digit_strings(hyps_ru))
        else:
            hyps_ru = decode_batch_greedy(
                logits_bpe, enc_lens, blank_index, tokenizer
            )
            hyps_digit.extend(hyps_to_digit_strings(hyps_ru))

    filenames: list[str] = []
    refs: list[str] = []
    flags: list[bool] = []
    for i in range(len(dev_ds)):
        row = dev_ds.df.iloc[i]
        filenames.append(str(row["filename"]))
        refs.append(str(int(row["transcription"])))
        flags.append(str(row["spk_id"]) in train_spk)

    return filenames, refs, hyps_digit, flags


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=str, help="Run model on dev.csv")
    src.add_argument("--pred-csv", type=str, help="CSV with filename + hyp column")
    p.add_argument("--hyp-col", type=str, default="hypothesis", help="Hyp column for --pred-csv")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--beam", action="store_true")
    p.add_argument("--kenlm", type=str, default=None)
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--beam-width", type=int, default=100)
    p.add_argument("--nbest-rerank-parse", type=int, default=0)
    p.add_argument("--no-gpu-mel", action="store_true")
    p.add_argument(
        "--decode",
        type=str,
        choices=("auto", "digits", "bpe"),
        default="auto",
    )
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="If set, write per_utterance.csv, substitutions_top.csv, summary.json",
    )
    p.add_argument("--top-subs", type=int, default=40)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        fn, ref, hyp, ind = _decode_dev(args, dr, device)
    else:
        fn, ref, hyp, ind = _load_preds_csv(
            dr / "dev.csv", dr, Path(args.pred_csv), args.hyp_col
        )

    rows = build_error_table(fn, ref, hyp, ind)
    summary = summarize(rows)
    print_report(summary)
    print()
    print("--- Top substitution chunks (errors only) ---")
    sub_c = aggregate_substitutions(rows, only_errors=True)
    for (a, b), c in sub_c.most_common(15):
        print(f"  '{a}' → '{b}'   ×{c}")

    if args.out_dir:
        save_artifacts(rows, summary, args.out_dir, top_k_subs=args.top_subs)
        print(f"\nWrote artifacts under {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
