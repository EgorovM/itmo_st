"""
Helpers for BPE+CTC decoding. pyctcdecode may return glued token strings (no spaces) for
Whitespace BPE; :func:`recover_spaced_ru_for_rus2num` restores spaces for :mod:`russian_numbers.ru_num_parser`.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer


def _strip_beam_artifacts(s: str) -> str:
    return s.replace("<|pad|>", "").replace("<pad>", "")


def _build_vocab_longest_first(tokenizer: Tokenizer) -> tuple[str, ...]:
    n = tokenizer.get_vocab_size()
    words: list[str] = []
    for i in range(n):
        w = tokenizer.id_to_token(i) or ""
        w = w if w else f"#{i}"
        if w in ("<unk>", "<pad>", "<|pad|>"):
            continue
        words.append(w)
    words.sort(key=len, reverse=True)
    return tuple(words)


@lru_cache(maxsize=16)
def _vocab_longest_first_cached(tokenizer_json_path: str) -> tuple[str, ...]:
    t = Tokenizer.from_file(tokenizer_json_path)
    return _build_vocab_longest_first(t)


def recover_spaced_ru_for_rus2num(
    raw: str,
    tokenizer: Tokenizer,
    *,
    tokenizer_path: str | Path | None = None,
) -> str:
    """
    If *raw* already has spaces, normalize; otherwise segment glued BPE tokens using
    longest-prefix match against the tokenizer vocabulary.
    Pass *tokenizer_path* (``tokenizer.json``) to reuse a cached vocabulary list.
    """
    s = _strip_beam_artifacts(raw).strip()
    if not s:
        return ""
    if " " in s:
        return re.sub(r"\s+", " ", s).strip()

    if tokenizer_path is not None:
        vocab = _vocab_longest_first_cached(str(tokenizer_path))
    else:
        vocab = _build_vocab_longest_first(tokenizer)

    pos = 0
    parts: list[str] = []
    while pos < len(s):
        matched = False
        for w in vocab:
            if s.startswith(w, pos):
                parts.append(w)
                pos += len(w)
                matched = True
                break
        if not matched:
            parts.append(s[pos])
            pos += 1
    return " ".join(parts).strip()
