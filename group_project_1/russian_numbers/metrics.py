from __future__ import annotations

from typing import Iterable, Sequence

import jiwer


def cer_per_sample(refs: Sequence[str], hyps: Sequence[str]) -> list[float]:
    out: list[float] = []
    for r, h in zip(refs, hyps, strict=True):
        if len(r) == 0:
            out.append(0.0 if len(h) == 0 else 1.0)
            continue
        out.append(jiwer.cer(r, h))
    return out


def harmonic_mean(a: float, b: float) -> float:
    if a <= 0 and b <= 0:
        return 0.0
    if a <= 0:
        return b
    if b <= 0:
        return a
    return 2 * a * b / (a + b)


def competition_score(
    refs: Sequence[str],
    hyps: Sequence[str],
    is_ind: Iterable[bool],
) -> tuple[float, float, float, float]:
    """
    Returns (cer_ind_mean, cer_ood_mean, harmonic_cer, macro_avg_cer).
    Competition uses harmonic mean of average CER on inD vs ooD.
    """
    ind_cers: list[float] = []
    ood_cers: list[float] = []
    for r, h, ind in zip(refs, hyps, is_ind, strict=True):
        if len(r) == 0:
            c = 0.0 if len(h) == 0 else 1.0
        else:
            c = jiwer.cer(r, h)
        if ind:
            ind_cers.append(c)
        else:
            ood_cers.append(c)
    mi = sum(ind_cers) / len(ind_cers) if ind_cers else 0.0
    mo = sum(ood_cers) / len(ood_cers) if ood_cers else 0.0
    hmean = harmonic_mean(mi, mo)
    macro = 0.5 * (mi + mo)
    return mi, mo, hmean, macro
