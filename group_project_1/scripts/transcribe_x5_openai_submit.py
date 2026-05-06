#!/usr/bin/env python3
"""Transcribe test set via X5 OpenAI-compatible /api/v1/audio/transcriptions, RU parser → submission CSV."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from tqdm import tqdm

from russian_numbers.config import data_root
from russian_numbers.postprocess import ru_words_to_int


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
    boundary: str,
) -> bytes:
    crlf = b"\r\n"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f"--{boundary}".encode() + crlf)
        parts.append(f'Content-Disposition: form-data; name="{name}"'.encode() + crlf)
        parts.append(crlf)
        parts.append(value.encode("utf-8") + crlf)
    fn = file_path.name
    parts.append(f"--{boundary}".encode() + crlf)
    parts.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{fn}"'.encode()
        + crlf
    )
    parts.append(b"Content-Type: application/octet-stream" + crlf)
    parts.append(crlf)
    parts.append(file_path.read_bytes() + crlf)
    parts.append(f"--{boundary}--".encode() + crlf)
    return b"".join(parts)


def transcribe_one(
    url: str,
    audio_path: Path,
    model: str,
    language: str | None,
    headers: dict[str, str],
    timeout: int,
) -> str:
    boundary = uuid.uuid4().hex
    fields: dict[str, str] = {
        "model": model,
        "response_format": "json",
        "stream": "false",
    }
    if language:
        fields["language"] = language
    body = _encode_multipart(fields, "file", audio_path, boundary)
    req_headers = {
        **headers,
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(body)),
    }
    req = Request(url, data=body, headers=req_headers, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data: dict[str, Any] = json.loads(raw)
    text = data.get("text")
    if not isinstance(text, str):
        raise ValueError(f"bad response: {raw[:500]}")
    return text


def auth_headers() -> dict[str, str]:
    tok = (
        os.environ.get("SPEECH_TECH_API_TOKEN")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not tok:
        return {}
    if tok.lower().startswith("bearer "):
        return {"Authorization": tok}
    return {"Authorization": f"Bearer {tok}"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument(
        "--test-csv",
        type=str,
        default=None,
        help="default: <data-root>/test.csv",
    )
    p.add_argument(
        "--api-base",
        type=str,
        default="https://speech-tech-api.hgx.dmp.x5.ru",
    )
    p.add_argument("--model", type=str, default="x5-asr-small-numbers")
    p.add_argument("--language", type=str, default="ru")
    p.add_argument(
        "--out",
        type=str,
        default="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/submission.csv",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--retry-sleep", type=float, default=1.5)
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    test_csv = Path(args.test_csv or (dr / "test.csv"))
    url = args.api_base.rstrip("/") + "/api/v1/audio/transcriptions"
    hdrs = auth_headers()

    df = pd.read_csv(test_csv)
    if "filename" not in df.columns:
        raise SystemExit("test.csv must have column 'filename'")

    tasks: list[tuple[int, str, Path]] = []
    for i, row in df.iterrows():
        rel = str(row["filename"])
        path = dr / rel
        if not path.is_file():
            raise SystemExit(f"missing audio: {path}")
        tasks.append((int(i), rel, path))

    results: dict[int, tuple[str, int]] = {}

    def work(idx: int, rel: str, path: Path) -> tuple[int, str, int, str]:
        last_err = ""
        for attempt in range(args.retries):
            try:
                text = transcribe_one(
                    url,
                    path,
                    args.model,
                    args.language or None,
                    hdrs,
                    args.timeout,
                )
                n = ru_words_to_int(text)
                return idx, rel, n, text
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as e:
                last_err = repr(e)
                if attempt + 1 < args.retries:
                    time.sleep(args.retry_sleep * (attempt + 1))
        tqdm.write(f"FAIL {rel} after {args.retries}: {last_err}")
        return idx, rel, 1000, ""

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(work, *t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="transcribe"):
            idx, rel, n, _text = fut.result()
            results[idx] = (rel, n)

    rows = [results[int(i)] for i in range(len(df))]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["filename", "transcription"]).to_csv(
        out_path, index=False
    )
    print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
