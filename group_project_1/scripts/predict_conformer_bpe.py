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
)
from russian_numbers.dataset import NumbersTestDataset as _TestDs
from russian_numbers.dataset import collate_test, collate_test_wave
from russian_numbers.feat_gpu import LogMelGpu, wav_lengths_to_mel_lengths
from russian_numbers.postprocess import ru_words_to_int
from russian_numbers.tta import forward_bpe_tta_logits, parse_speed_list


def _int_from_digit_hyp(s: str) -> int:
    s = s.strip()
    if not s:
        return 0
    try:
        return int(s)
    except ValueError:
        return 0


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--out", type=str, default="submission_conformer_bpe.csv")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers; use 0 on flaky NFS (avoids worker/pin_memory issues).",
    )
    p.add_argument("--beam", action="store_true")
    p.add_argument("--kenlm", type=str, default=None)
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--beam-width", type=int, default=100)
    p.add_argument(
        "--nbest-rerank-parse",
        type=int,
        default=0,
        help="With --beam: rerank top-N beams by RU parser acceptance (see eval script).",
    )
    p.add_argument("--no-gpu-mel", action="store_true")
    p.add_argument(
        "--decode",
        type=str,
        choices=("auto", "digits", "bpe"),
        default="auto",
        help="auto: digit-head if multi-task ckpt else BPE+RU parser.",
    )
    p.add_argument(
        "--tta-speeds",
        type=str,
        default="",
        help="BPE-only: comma speeds e.g. 0.96,1.0,1.04 — multi-speed logits, align-mean (needs GPU mel).",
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

    test_ds = _TestDs(
        dr / "test.csv",
        dr,
        return_waveform=use_wave,
        utterance_cmvn=utt_cmvn and not use_wave,
    )
    dl_kw: dict = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_test_wave if use_wave else collate_test,
        pin_memory=device.type == "cuda" and args.num_workers > 0,
    )
    loader = DataLoader(test_ds, **dl_kw)

    if use_digit_decode and not multitask:
        raise SystemExit(
            "--decode digits needs a multi-task checkpoint. Use --decode bpe or train with --lambda-digit > 0."
        )
    if args.beam and use_digit_decode:
        raise SystemExit("Use --decode bpe with --beam (KenLM on BPE tokens).")
    if args.tta_speeds.strip() and multitask:
        raise SystemExit("--tta-speeds is only implemented for BPE-only checkpoints.")
    if args.tta_speeds.strip() and not use_wave:
        raise SystemExit("--tta-speeds requires batched GPU log-mel (CUDA, omit --no-gpu-mel).")

    decoder = None
    if args.beam:
        decoder = build_pyctc_decoder(
            tokenizer, args.kenlm, alpha=args.alpha, beta=args.beta
        )

    rows: list[tuple[str, int]] = []
    for batch in loader:
        if use_wave and feat is not None:
            wavs, wav_lens, names = batch
            wavs = wavs.to(device, non_blocking=True, dtype=torch.float32)
            wav_lens = wav_lens.to(device, non_blocking=True)
            if args.tta_speeds.strip() and not multitask:
                speeds = parse_speed_list(args.tta_speeds)
                logits_bpe, enc_lens = forward_bpe_tta_logits(
                    model, feat, wavs, wav_lens, speeds, device
                )
            else:
                with torch_amp.autocast(device_type=device.type, enabled=False):
                    mels = feat(wavs)
                mel_lens = wav_lengths_to_mel_lengths(wav_lens).clamp(max=mels.size(-1))
                with torch_amp.autocast(
                    device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16
                ):
                    if multitask:
                        logits_bpe, logits_digit, enc_lens = model(mels, mel_lens)
                    else:
                        logits_bpe, enc_lens = model(mels, mel_lens)
        else:
            mels, mel_lens, names = batch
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
            hyps_d = decode_batch_greedy_digits(logits_digit, enc_lens)
            for name, h in zip(names, hyps_d, strict=True):
                rows.append((name, _int_from_digit_hyp(h)))
        elif decoder is not None:
            hyps = decode_batch_beam(
                decoder,
                logits_bpe,
                enc_lens,
                tokenizer=tokenizer,
                tokenizer_path=tok_path,
                beam_width=args.beam_width,
                nbest_rerank_parse=args.nbest_rerank_parse,
            )
            for name, h in zip(names, hyps, strict=True):
                rows.append((name, int(ru_words_to_int(h))))
        else:
            hyps = decode_batch_greedy(logits_bpe, enc_lens, blank_index, tokenizer)
            for name, h in zip(names, hyps, strict=True):
                rows.append((name, int(ru_words_to_int(h))))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["filename", "transcription"])
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
