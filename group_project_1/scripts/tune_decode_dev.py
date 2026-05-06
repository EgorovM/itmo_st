#!/usr/bin/env python3
"""
Compare decode paths on dev (one forward pass per batch): digit-head greedy, BPE greedy+RU parser,
optional BPE beam (+ KenLM). Prints competition harmonic CER for each — pick the best for predict.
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-gpu-mel", action="store_true")
    p.add_argument("--kenlm", type=str, default=None, help="Optional .arpa or .bin for beam")
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--beam-width", type=int, default=100)
    p.add_argument("--nbest-rerank-parse", type=int, default=0)
    p.add_argument("--skip-beam", action="store_true", help="Only digit + BPE greedy (faster)")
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
    loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_bpe_wave if use_wave else collate_bpe,
        pin_memory=device.type == "cuda" and args.num_workers > 0,
    )

    decoder = None
    if not args.skip_beam:
        decoder = build_pyctc_decoder(
            tokenizer, args.kenlm, alpha=args.alpha, beta=args.beta
        )

    hy_d: list[str] = []
    hy_bg: list[str] = []
    hy_bb: list[str] = []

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
                hy_d.extend(decode_batch_greedy_digits(logits_digit, enc_lens))
            else:
                logits_bpe, enc_lens = model(mels, mel_lens)
            ru_g = decode_batch_greedy(
                logits_bpe, enc_lens, blank_index, tokenizer
            )
            hy_bg.extend(hyps_to_digit_strings(ru_g))
            if decoder is not None:
                ru_b = decode_batch_beam(
                    decoder,
                    logits_bpe,
                    enc_lens,
                    tokenizer=tokenizer,
                    tokenizer_path=tok_path,
                    beam_width=args.beam_width,
                    nbest_rerank_parse=args.nbest_rerank_parse,
                )
                hy_bb.extend(hyps_to_digit_strings(ru_b))

    refs: list[str] = []
    ind_flags: list[bool] = []
    for i in range(len(dev_ds)):
        row = dev_ds.df.iloc[i]
        refs.append(str(int(row["transcription"])))
        ind_flags.append(str(row["spk_id"]) in train_spk)

    def _line(name: str, hyps: list[str]) -> None:
        mi, mo, hm, _ = competition_score(refs, hyps, ind_flags)
        print(
            f"{name:28}  harmonic={hm*100:.4f}%  inD={mi*100:.4f}%  ooD={mo*100:.4f}%"
        )

    print(f"checkpoint: {args.checkpoint}")
    print(f"dev={len(dev_ds)}  multitask={multitask}  beam={'off' if args.skip_beam else 'on'}  kenlm={args.kenlm or 'none'}")
    print()
    if multitask:
        _line("digit-head greedy", hy_d)
    _line("BPE greedy + RU parser", hy_bg)
    if decoder is not None and hy_bb:
        lm = f"  α={args.alpha} β={args.beta}"
        _line(f"BPE beam + LM{lm}", hy_bb)
    print()
    print("Lower harmonic is better. For predict, use --decode digits|bpe and --beam/--kenlm matching the winner.")


if __name__ == "__main__":
    main()
