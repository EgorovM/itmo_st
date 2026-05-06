#!/usr/bin/env python3
"""
Offline decode sweep on logits saved by scripts/dump_dev_logits.py (fast CPU/GPU decode-only).

Grids:
  - KenLM: optional --kenlm + --alphas × --betas (always includes a no-LM baseline unless --skip-no-lm)
  - Beam: --beam-widths × --nbest-rerank-parse values

Example overnight:
  uv run python scripts/dump_dev_logits.py --checkpoint best.pt --out /tmp/dev_logits.pt --tta-speeds 0.96,1.0,1.04
  uv run python scripts/grid_decode_dev.py --logits /tmp/dev_logits.pt --kenlm corpus.bin \\
      --alphas 0.35,0.45,0.55,0.65 --betas 0.8,1.2,1.6,2.0 --beam-widths 100,128,150 --nbests 8,16,24,32
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from russian_numbers.bpe_tokenizer import load_bpe_tokenizer
from russian_numbers.ctc_beam import build_pyctc_decoder, decode_batch_beam, hyps_to_digit_strings
from russian_numbers.metrics import competition_score


def _parse_csv_floats(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_csv_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logits", type=str, required=True, help="Path from dump_dev_logits.py")
    p.add_argument("--kenlm", type=str, default=None, help="KenLM .bin (optional)")
    p.add_argument(
        "--skip-no-lm",
        action="store_true",
        help="Do not run baseline decoder without KenLM",
    )
    p.add_argument("--alphas", type=str, default="0.35,0.45,0.55,0.65")
    p.add_argument("--betas", type=str, default="0.8,1.2,1.6,2.0")
    p.add_argument("--beam-widths", type=str, default="100,128,150")
    p.add_argument("--nbests", type=str, default="8,16,24,32")
    p.add_argument("--decode-batch", type=int, default=32, help="Utterances per decode_batch_beam call")
    p.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="Write all results as CSV (columns: kenlm, alpha, beta, beam, nbest, harmonic, inD, ooD)",
    )
    args = p.parse_args()

    try:
        data = torch.load(args.logits, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(args.logits, map_location="cpu")
    tok_path = Path(data["tokenizer_path"])
    tokenizer = load_bpe_tokenizer(tok_path)
    logits_list: list[torch.Tensor] = data["logits_list"]
    refs: list[str] = data["refs"]
    ind_flags: list[bool] = data["ind_flags"]

    alphas = _parse_csv_floats(args.alphas)
    betas = _parse_csv_floats(args.betas)
    beam_widths = _parse_csv_ints(args.beam_widths)
    nbests = _parse_csv_ints(args.nbests)

    dec_cfgs: list[tuple[str | None, float, float]] = []
    if not args.skip_no_lm:
        dec_cfgs.append((None, 0.55, 1.2))
    if args.kenlm:
        km = str(Path(args.kenlm).resolve())
        if not Path(km).is_file():
            raise SystemExit(f"KenLM not found: {km}")
        for a in alphas:
            for b in betas:
                dec_cfgs.append((km, a, b))
    elif not dec_cfgs:
        raise SystemExit("Provide --kenlm or omit --skip-no-lm (need at least one decoder config).")

    rows_out: list[dict[str, float | str | int]] = []

    for km, alpha, beta in dec_cfgs:
        decoder = build_pyctc_decoder(tokenizer, km, alpha=alpha, beta=beta)
        for bw in beam_widths:
            for nb in nbests:
                hyps_digit: list[str] = []
                for i in range(0, len(logits_list), args.decode_batch):
                    chunk = logits_list[i : i + args.decode_batch]
                    t_max = max(x.size(0) for x in chunk)
                    c = chunk[0].size(-1)
                    padded = torch.zeros(len(chunk), t_max, c, dtype=torch.float32)
                    lens = torch.zeros(len(chunk), dtype=torch.long)
                    for j, x in enumerate(chunk):
                        padded[j, : x.size(0)] = x.float()
                        lens[j] = x.size(0)
                    ru = decode_batch_beam(
                        decoder,
                        padded,
                        lens,
                        tokenizer=tokenizer,
                        tokenizer_path=tok_path,
                        beam_width=bw,
                        nbest_rerank_parse=nb,
                    )
                    hyps_digit.extend(hyps_to_digit_strings(ru))
                mi, mo, hm, _ = competition_score(refs, hyps_digit, ind_flags)
                km_s = (km or "none")[:48]
                line = (
                    f"kenlm={km_s:<48}  α={alpha:.3f} β={beta:.3f}  "
                    f"beam={bw} nbest={nb:2d}  harmonic={hm*100:.4f}%  inD={mi*100:.4f}%  ooD={mo*100:.4f}%"
                )
                print(line, flush=True)
                rows_out.append(
                    {
                        "kenlm": km or "",
                        "alpha": alpha,
                        "beta": beta,
                        "beam_width": bw,
                        "nbest": nb,
                        "harmonic": hm,
                        "inD": mi,
                        "ooD": mo,
                    }
                )

    if args.csv_out:
        outp = Path(args.csv_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["kenlm", "alpha", "beta", "beam_width", "nbest", "harmonic", "inD", "ooD"],
            )
            w.writeheader()
            w.writerows(rows_out)
        print(f"Wrote {len(rows_out)} rows to {outp.resolve()}")


if __name__ == "__main__":
    main()
