#!/usr/bin/env python3
"""Train a whitespace BPE tokenizer on Russian numeral phrases + synthetic coverage."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from russian_numbers.bpe_tokenizer import train_bpe_tokenizer
from russian_numbers.config import data_root
from russian_numbers.russian_labels import int_to_ru_words, synthetic_corpus_lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument(
        "--out",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/bpe/tokenizer.json",
    )
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--min-frequency", type=int, default=1)
    p.add_argument("--synthetic-lines", type=int, default=350_000)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    train_df = pd.read_csv(dr / "train.csv")
    lines = [int_to_ru_words(int(x)) for x in train_df["transcription"].tolist()]
    lines += synthetic_corpus_lines(
        args.synthetic_lines, seed=args.seed, lo=1, hi=999_999
    )
    out = Path(args.out)
    tok = train_bpe_tokenizer(
        lines, out, vocab_size=args.vocab_size, min_frequency=args.min_frequency
    )
    print(f"Saved tokenizer vocab_size={tok.get_vocab_size()} -> {out}")


if __name__ == "__main__":
    main()
