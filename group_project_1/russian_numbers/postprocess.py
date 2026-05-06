from __future__ import annotations

import re

from russian_numbers.ru_num_parser import parse_ru_number_words


def normalize_ru_hyp(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("ё", "е")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s\-]", "", s, flags=re.UNICODE)
    return s.strip()


def ru_words_to_int(text: str, fallback: int = 1000) -> int:
    """Map decoded Russian number phrase to integer; robust to minor noise."""
    t = normalize_ru_hyp(text)
    if not t:
        return fallback
    v, ok = parse_ru_number_words(t)
    return v if ok else fallback


def ru_words_to_int_with_ok(text: str) -> tuple[int, bool]:
    """Returns (value, ok); ``ok`` is False on empty input or failed parse (then value is 1000)."""
    t = normalize_ru_hyp(text)
    if not t:
        return 1000, False
    return parse_ru_number_words(t)
