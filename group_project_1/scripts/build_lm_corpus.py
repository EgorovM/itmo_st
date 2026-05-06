#!/usr/bin/env python3
"""Build a line-per-utterance Russian text corpus for KenLM (spoken-number phrases)."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from russian_numbers.config import data_root
from russian_numbers.russian_labels import int_to_ru_words, synthetic_corpus_lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--train-csv", type=str, default="train.csv", help="Relative to data-root")
    p.add_argument("--out", type=str, required=True, help="Output .txt (UTF-8, one phrase per line)")
    p.add_argument("--synthetic-lines", type=int, default=500_000, help="Extra random int phrases")
    p.add_argument("--synth-lo", type=int, default=1)
    p.add_argument("--synth-hi", type=int, default=999_999)
    p.add_argument("--synth-seed", type=int, default=42)
    p.add_argument("--shuffle", action="store_true", help="Shuffle lines before write")
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    train_path = dr / args.train_csv
    if not train_path.is_file():
        raise SystemExit(f"Missing {train_path}")

    import pandas as pd

    df = pd.read_csv(train_path)
    lines: list[str] = []
    for _, row in df.iterrows():
        n = int(row["transcription"])
        lines.append(int_to_ru_words(n))

    syn = synthetic_corpus_lines(
        args.synthetic_lines, seed=args.synth_seed, lo=args.synth_lo, hi=args.synth_hi
    )
    lines.extend(syn)

    if args.shuffle:
        rng = random.Random(args.synth_seed)
        rng.shuffle(lines)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for t in lines:
            f.write(t.strip() + "\n")

    print(f"Wrote {len(lines)} lines to {out.resolve()}")


if __name__ == "__main__":
    main()
