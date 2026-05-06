#!/usr/bin/env python3
"""Reference-free stats for a Kaggle-style submission CSV (filename, transcription)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from russian_numbers.error_analysis import print_test_submission_report, summarize_test_submission


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=str, help="submission.csv")
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON line after human report",
    )
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    if "transcription" not in df.columns:
        raise SystemExit("CSV must have column 'transcription'")
    summ = summarize_test_submission(df["transcription"].tolist())
    print_test_submission_report(summ)
    if args.json:
        import json

        print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
