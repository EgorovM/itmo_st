from __future__ import annotations

import random
import re

from num2words import num2words


def int_to_ru_words(n: int) -> str:
    """Canonical lowercase Russian words for integer n (num2words)."""
    return num2words(int(n), lang="ru")


def augment_ru_phrase(text: str) -> str:
    """
    Light text augmentation for LM / tokenizer robustness.
    Keeps semantics; ASR still sees the same spoken form in-distribution.
    """
    t = text.strip().lower()
    t = re.sub(r"\s+", " ", t)
    # random double-space variant (normalized back for targets we usually keep single space)
    if random.random() < 0.08:
        words = t.split()
        if len(words) > 2:
            i = random.randint(0, len(words) - 2)
            words[i] = words[i] + " "
            t = " ".join(words).replace("  ", " ")
    if random.random() < 0.05:
        # rare typo-like swap of adjacent chars inside a long token (very light)
        chars = list(t)
        for _ in range(random.randint(1, 2)):
            idxs = [i for i, c in enumerate(chars) if c.isalpha()]
            if len(idxs) < 2:
                break
            a, b = sorted(random.sample(idxs, 2))
            if abs(a - b) == 1:
                chars[a], chars[b] = chars[b], chars[a]
        t = "".join(chars)
    return t.strip()


def synthetic_corpus_lines(n_lines: int, seed: int = 0, lo: int = 1, hi: int = 999_999) -> list[str]:
    """Random integers in [lo, hi] -> Russian phrases (for BPE / LM coverage)."""
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(n_lines):
        v = rng.randint(lo, hi)
        out.append(int_to_ru_words(v))
    return out
