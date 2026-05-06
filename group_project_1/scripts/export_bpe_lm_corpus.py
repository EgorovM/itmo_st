#!/usr/bin/env python3
"""Export a text corpus for KenLM: one sentence per line (Russian words, human-readable)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from russian_numbers.config import data_root
from russian_numbers.russian_labels import int_to_ru_words, synthetic_corpus_lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument(
        "--out",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/lm/russian_numbers_ru.txt",
    )
    p.add_argument("--synthetic-lines", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    train_df = pd.read_csv(dr / "train.csv")
    lines = [int_to_ru_words(int(x)) for x in train_df["transcription"].tolist()]
    lines += synthetic_corpus_lines(
        args.synthetic_lines, seed=args.seed, lo=1000, hi=999_999
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in lines:
            f.write(s.strip() + "\n")
    print(f"Wrote {len(lines)} lines to {out}")
    print("KenLM (example): lmplz -o 5 < file.txt > lm.arpa && build_binary lm.arpa lm.bin")


if __name__ == "__main__":
    main()
