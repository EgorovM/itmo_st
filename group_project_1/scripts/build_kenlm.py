#!/usr/bin/env python3
"""
Train a KenLM n-gram LM (ARPA + binary) from a text corpus using KenLM C++ tools.

Requires ``lmplz`` and ``build_binary`` on PATH (install KenLM: https://github.com/kpu/kenlm),
or set ``KENLM_BIN`` to the directory containing them.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _find_exe(name: str) -> str | None:
    kenlm_bin = os.environ.get("KENLM_BIN", "").strip()
    if kenlm_bin:
        p = Path(kenlm_bin) / name
        if p.is_file():
            return str(p)
    return shutil.which(name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=str, required=True, help="Input UTF-8 text, one sentence per line")
    p.add_argument("--arpa-out", type=str, default=None, help="Default: corpus path with .arpa")
    p.add_argument("--bin-out", type=str, default=None, help="Default: corpus path with .bin")
    p.add_argument("--order", type=int, default=5, help="N-gram order (3–6 typical)")
    p.add_argument(
        "--memory",
        type=str,
        default="2G",
        help="lmplz -S memory (e.g. 2G, 4G)",
    )
    args = p.parse_args()

    corpus = Path(args.corpus).resolve()
    if not corpus.is_file():
        raise SystemExit(f"Corpus not found: {corpus}")

    arpa = Path(args.arpa_out or str(corpus) + ".arpa").resolve()
    kbin = Path(args.bin_out or str(corpus) + ".bin").resolve()

    lmplz = _find_exe("lmplz")
    build_binary = _find_exe("build_binary")
    if not lmplz or not build_binary:
        raise SystemExit(
            "KenLM tools not found. Install KenLM and add lmplz + build_binary to PATH, "
            "or set KENLM_BIN to their directory. See https://github.com/kpu/kenlm"
        )

    arpa.parent.mkdir(parents=True, exist_ok=True)

    # lmplz reads corpus from stdin
    print(f"Running lmplz -o {args.order} -> {arpa}", flush=True)
    with open(corpus, "rb") as fin, open(arpa, "wb") as fout:
        subprocess.run(
            [lmplz, "-o", str(args.order), "-S", args.memory],
            stdin=fin,
            stdout=fout,
            check=True,
        )

    print(f"Running build_binary -> {kbin}", flush=True)
    subprocess.run([build_binary, str(arpa), str(kbin)], check=True)
    print(f"Done. KenLM binary: {kbin}")


if __name__ == "__main__":
    main()
