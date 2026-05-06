"""
Parse Russian cardinal number phrases (same family as ``num2words(..., lang='ru')``)
into integers in [0, 999_999]. No external rus2num dependency.
"""
from __future__ import annotations

import re
from typing import Sequence

# --- Lexicon (lowercase, ё → е) ---

_H = {
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
}

_T = {
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
}

_E = {
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
}

_M = {
    "один": 1,
    "два": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}

_F = {
    "одна": 1,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
}

_TH_MARKERS = frozenset({"тысяча", "тысячи", "тысяч"})


def _norm(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("ё", "е")
    s = re.sub(r"[^\w\s\-]", "", s, flags=re.UNICODE)
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _unit(tok: str, *, feminine: bool) -> int | None:
    if feminine:
        if tok in _F:
            return _F[tok]
        if tok in _M and tok not in ("один", "два"):
            return _M[tok]
    if tok in _M:
        return _M[tok]
    return None


def _parse_0_999(words: Sequence[str], start: int, *, feminine: bool) -> tuple[int, int]:
    """
    Parse a Russian 0..999 block starting at ``start``.
    Returns (value, next_index). Raises ValueError on failure.
    """
    i = start
    n = len(words)
    if i >= n:
        raise ValueError("empty chunk")

    val = 0

    if words[i] in _H:
        val += _H[words[i]]
        i += 1

    if i < n and words[i] in _E:
        val += _E[words[i]]
        i += 1
        if i != n:
            raise ValueError("trailing garbage after teen")
        return val, i

    if i < n and words[i] in _T:
        val += _T[words[i]]
        i += 1

    if i < n:
        u = _unit(words[i], feminine=feminine)
        if u is not None:
            val += u
            i += 1

    if i != n:
        raise ValueError(f"unparsed remainder: {words[i:]}")
    return val, i


def parse_ru_number_words(text: str) -> tuple[int, bool]:
    """
    Parse normalized Russian number phrase.

    Returns ``(value, ok)`` where ``ok`` is True iff the whole string was consumed
    and the value is in [0, 999_999].
    """
    t = _norm(text)
    if not t:
        return 1000, False
    if t == "ноль":
        return 0, True

    words = t.split()
    try:
        # Single block < 1000
        if not any(w in _TH_MARKERS for w in words):
            v, j = _parse_0_999(words, 0, feminine=False)
            if v > 999:
                return 1000, False
            return v, True

        # Split at thousands marker (exactly one for competition range)
        try:
            k = next(i for i, w in enumerate(words) if w in _TH_MARKERS)
        except StopIteration:
            return 1000, False

        left, marker, right = words[:k], words[k], words[k + 1 :]
        if not left:
            return 1000, False

        th, li = _parse_0_999(left, 0, feminine=True)
        if th == 0 or th > 999:
            return 1000, False

        rem = 0
        if right:
            rem, ri = _parse_0_999(right, 0, feminine=False)
            if rem > 999:
                return 1000, False

        out = th * 1000 + rem
        if out > 999_999:
            return 1000, False
        return out, True
    except ValueError:
        return 1000, False


def ru_words_to_int(text: str, fallback: int = 1000) -> int:
    """Map decoded phrase to integer; on failure returns *fallback* (default 1000)."""
    v, ok = parse_ru_number_words(text)
    return v if ok else fallback


def ru_words_to_int_with_ok(text: str) -> tuple[int, bool]:
    """Returns (value, ok) with same semantics as :func:`parse_ru_number_words`."""
    return parse_ru_number_words(text)
