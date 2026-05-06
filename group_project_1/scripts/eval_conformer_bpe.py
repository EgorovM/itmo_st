#!/usr/bin/env python3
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
from russian_numbers.feat_gpu import LogMelGpu, wav_lengths_to_mel_lengths
from russian_numbers.metrics import competition_score


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--beam", action="store_true")
    p.add_argument("--kenlm", type=str, default=None)
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument(
        "--beam-width",
        type=int,
        default=100,
        help="pyctcdecode beam width (also used as minimum when --nbest-rerank-parse > 0).",
    )
    p.add_argument(
        "--nbest-rerank-parse",
        type=int,
        default=0,
        help=(
            "If >0 with --beam: take top-N beam strings, prefer ones the RU number parser accepts "
            "(by decoder combined score among parseable). 0 = top beam only."
        ),
    )
    p.add_argument("--no-gpu-mel", action="store_true")
    p.add_argument(
        "--decode",
        type=str,
        choices=("auto", "digits", "bpe"),
        default="auto",
        help="auto: digit-head if multi-task ckpt else BPE+RU parser. digits/bpe: force path.",
    )
    p.add_argument(
        "--full-report",
        action="store_true",
        help=(
            "Multi-task only (ignored if single-head): one forward pass, print **both** dev scores — "
            "digit-head greedy vs BPE greedy+RU parser (fair comparison for submission path). "
            "Incompatible with --beam (use a second run with --decode bpe --beam)."
        ),
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers; 0 avoids NFS worker/pin_memory issues.",
    )
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_wave = device.type == "cuda" and not args.no_gpu_mel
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

    feat: LogMelGpu | None = None
    utt_cmvn = bool(ckpt.get("utterance_cmvn", False))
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

    if use_digit_decode and not multitask:
        raise SystemExit(
            "Digit decode requires a multi-task checkpoint (head_digit). "
            "Use --decode bpe or train with --lambda-digit > 0."
        )
    if args.beam and use_digit_decode:
        raise SystemExit("KenLM beam applies to BPE logits only; use --decode bpe with --beam.")
    if args.full_report and args.beam:
        raise SystemExit("--full-report cannot be combined with --beam; run a separate --decode bpe --beam job.")
    if args.full_report and not multitask:
        print("Note: --full-report applies only to multi-task checkpoints; running single-path eval.")

    decoder = None
    if args.beam:
        decoder = build_pyctc_decoder(
            tokenizer, args.kenlm, alpha=args.alpha, beta=args.beta
        )

    hyps_digit: list[str] = []
    hyps_digit_head: list[str] = []
    hyps_bpe_rus2num: list[str] = []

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
        if args.full_report and multitask:
            hyps_digit_head.extend(decode_batch_greedy_digits(logits_digit, enc_lens))
            hyps_ru = decode_batch_greedy(
                logits_bpe, enc_lens, blank_index, tokenizer
            )
            hyps_bpe_rus2num.extend(hyps_to_digit_strings(hyps_ru))
        elif use_digit_decode:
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

    refs: list[str] = []
    ind_flags: list[bool] = []
    for i in range(len(dev_ds)):
        row = dev_ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)

    def _print_block(title: str, hyps: list[str]) -> None:
        mi, mo, hmean, macro = competition_score(refs, hyps, ind_flags)
        print(title)
        print(f"  inD CER:      {mi*100:.4f}%  (mean char error vs ref digits, lower=better)")
        print(f"  ooD CER:      {mo*100:.4f}%")
        print(f"  harmonic:     {hmean*100:.4f}%  (competition-style)")
        print(f"  macro avg:    {macro*100:.4f}%")
        print()

    print(f"checkpoint: {args.checkpoint}")
    print(f"dev rows:   {len(dev_ds)}  |  multitask={multitask}  |  GPU mel={use_wave}")
    print("(All percentages are CER; lower is better — not accuracy.)\n")

    if args.full_report and multitask:
        _print_block("=== A) Digit-head greedy (CTC 0–9, no RU phrase parse) ===", hyps_digit_head)
        _print_block(
            "=== B) BPE greedy + RU parser (typical Kaggle pipeline for BPE submission) ===",
            hyps_bpe_rus2num,
        )
    else:
        mi, mo, hmean, macro = competition_score(refs, hyps_digit, ind_flags)
        mode = (
            "digit-head greedy"
            if use_digit_decode
            else ("BPE beam+LM" if decoder is not None else "BPE greedy + RU parser")
        )
        print(f"=== {mode} ===")
        print(f"dev digit CER inD:  {mi*100:.4f}%")
        print(f"dev digit CER ooD:  {mo*100:.4f}%")
        print(f"harmonic mean:      {hmean*100:.4f}%")
        print(f"macro avg:          {macro*100:.4f}%")


if __name__ == "__main__":
    main()
