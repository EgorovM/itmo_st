"""
Error taxonomy and aggregates for digit-string ASR (dev / ablations).

Designed for spoken integers: character-level CER, trailing-zero bias, anagram
(permutation) mistakes, and edit-operation breakdown via jiwer.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import jiwer
import pandas as pd

from russian_numbers.metrics import cer_per_sample, competition_score


def _lcp_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _lcsuf_len(a: str, b: str) -> int:
    i, j = len(a) - 1, len(b) - 1
    n = 0
    while i >= 0 and j >= 0 and a[i] == b[j]:
        n += 1
        i -= 1
        j -= 1
    return n


def _is_anagram(ref: str, hyp: str) -> bool:
    if len(ref) != len(hyp) or ref == hyp:
        return False
    return Counter(ref) == Counter(hyp)


def substitution_pairs_from_alignment(ref: str, hyp: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    o = jiwer.process_characters(ref, hyp)
    ref_tok = o.references[0]
    hyp_tok = o.hypotheses[0]
    for al in o.alignments[0]:
        if al.type == "substitute":
            r = "".join(ref_tok[al.ref_start_idx : al.ref_end_idx])
            h = "".join(hyp_tok[al.hyp_start_idx : al.hyp_end_idx])
            out.append((r, h))
    return out


def edits_from_alignment(ref: str, hyp: str) -> tuple[int, int, int, float]:
    """Returns (substitutions, insertions, deletions, cer)."""
    o = jiwer.process_characters(ref, hyp)
    return (
        int(o.substitutions),
        int(o.insertions),
        int(o.deletions),
        float(o.cer),
    )


def classify_error(
    ref: str, hyp: str, *, exact: bool, anagram: bool, hyp_t0: bool, ref_t0: bool
) -> str:
    if exact:
        return "ok"
    if anagram:
        return "anagram"
    if hyp_t0 and not ref_t0:
        return "hyp_trailing_zero"
    if len(ref) != len(hyp):
        return "length_mismatch"
    if ref[-1] != hyp[-1]:
        return "last_digit"
    return "other"


@dataclass
class ErrorRow:
    filename: str
    ref: str
    hyp: str
    cer: float
    exact: bool
    is_ind: bool
    ref_len: int
    hyp_len: int
    lcp_len: int
    lcsuf_len: int
    ref_ends_0: bool
    hyp_ends_0: bool
    anagram: bool
    category: str
    subs: int
    ins: int
    dels: int


def build_error_table(
    filenames: Sequence[str],
    refs: Sequence[str],
    hyps: Sequence[str],
    is_ind: Iterable[bool],
) -> list[ErrorRow]:
    cers = cer_per_sample(list(refs), list(hyps))
    rows: list[ErrorRow] = []
    for fn, r, h, ind, cer in zip(filenames, refs, hyps, is_ind, cers, strict=True):
        exact = r == h
        ref_t0 = len(r) > 0 and r[-1] == "0"
        hyp_t0 = len(h) > 0 and h[-1] == "0"
        anag = _is_anagram(r, h)
        subs, ins, dels, _ = edits_from_alignment(r, h)
        rows.append(
            ErrorRow(
                filename=fn,
                ref=r,
                hyp=h,
                cer=cer,
                exact=exact,
                is_ind=bool(ind),
                ref_len=len(r),
                hyp_len=len(h),
                lcp_len=_lcp_len(r, h),
                lcsuf_len=_lcsuf_len(r, h),
                ref_ends_0=ref_t0,
                hyp_ends_0=hyp_t0,
                anagram=anag,
                category=classify_error(
                    r, h, exact=exact, anagram=anag, hyp_t0=hyp_t0, ref_t0=ref_t0
                ),
                subs=subs,
                ins=ins,
                dels=dels,
            )
        )
    return rows


def aggregate_substitutions(
    rows: Sequence[ErrorRow], *, only_errors: bool = True
) -> Counter[tuple[str, str]]:
    c: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if only_errors and row.exact:
            continue
        for pair in substitution_pairs_from_alignment(row.ref, row.hyp):
            c[pair] += 1
    return c


def summarize(rows: Sequence[ErrorRow]) -> dict[str, Any]:
    n = len(rows)
    errs = [r for r in rows if not r.exact]
    ne = len(errs)

    def frac(cond: Iterable[bool]) -> float:
        s = sum(1 for x in cond if x)
        return s / n if n else 0.0

    def frac_err(cond: list[bool]) -> float:
        if not ne:
            return 0.0
        return sum(1 for x in cond if x) / ne

    ref_t0 = frac(r.ref_ends_0 for r in rows)
    hyp_t0 = frac(r.hyp_ends_0 for r in rows)
    err_hyp_t0_not_ref = frac_err(
        [r.hyp_ends_0 and not r.ref_ends_0 for r in errs]
    )
    anagram_share_err = frac_err([r.anagram for r in errs])

    total_subs = sum(r.subs for r in rows)
    total_ins = sum(r.ins for r in rows)
    total_dels = sum(r.dels for r in rows)
    ref_chars = sum(r.ref_len for r in rows)

    cat_err = Counter(r.category for r in errs)

    mean_lcp_err = (
        sum(r.lcp_len for r in errs) / ne if ne else 0.0
    )
    mean_suf_err = (
        sum(r.lcsuf_len for r in errs) / ne if ne else 0.0
    )

    by_len: dict[int, dict[str, float]] = {}
    for L in sorted({r.ref_len for r in rows}):
        sub = [r for r in rows if r.ref_len == L]
        if not sub:
            continue
        cers_l = [r.cer for r in sub]
        by_len[L] = {
            "n": float(len(sub)),
            "mean_cer": sum(cers_l) / len(cers_l),
            "exact_rate": sum(1 for r in sub if r.exact) / len(sub),
        }

    refs_all = [r.ref for r in rows]
    hyps_all = [r.hyp for r in rows]
    ind_all = [r.is_ind for r in rows]
    mi, mo, hmean, macro = competition_score(refs_all, hyps_all, ind_all)

    return {
        "n_samples": n,
        "n_errors": ne,
        "error_rate": ne / n if n else 0.0,
        "mean_cer": sum(r.cer for r in rows) / n if n else 0.0,
        "micro_cer": (total_subs + total_ins + total_dels) / ref_chars
        if ref_chars
        else 0.0,
        "competition_hmean": hmean,
        "mean_cer_ind": mi,
        "mean_cer_ood": mo,
        "macro_cer": macro,
        "frac_ref_ends_0": ref_t0,
        "frac_hyp_ends_0": hyp_t0,
        "delta_trailing0_hyp_minus_ref": hyp_t0 - ref_t0,
        "frac_errors_hyp_ends0_when_ref_not": err_hyp_t0_not_ref,
        "frac_errors_anagram": anagram_share_err,
        "edit_totals": {
            "substitutions": total_subs,
            "insertions": total_ins,
            "deletions": total_dels,
        },
        "error_categories_share_of_errors": {
            k: v / ne for k, v in sorted(cat_err.items()) if ne
        },
        "error_categories_count": dict(sorted(cat_err.items())),
        "by_ref_length": by_len,
        "on_errors_mean_lcp_len": mean_lcp_err,
        "on_errors_mean_lcsuf_len": mean_suf_err,
    }


def print_report(summary: dict[str, Any], top_k_subs: int = 12) -> None:
    print("=== Dev error analysis ===\n")
    print(f"Samples: {summary['n_samples']}  |  errors: {summary['n_errors']} "
          f"({summary['error_rate']*100:.2f}% seq error rate)")
    print(f"Mean CER (per utterance avg): {summary['mean_cer']*100:.4f}%")
    print(f"Micro CER (edits / ref chars): {summary['micro_cer']*100:.4f}%")
    print(
        f"Competition-style harmonic (mean CER inD/ooD): "
        f"{summary['competition_hmean']*100:.4f}%  "
        f"(inD {summary['mean_cer_ind']*100:.4f}%, "
        f"ooD {summary['mean_cer_ood']*100:.4f}%)"
    )
    print()
    print("--- Trailing zero ---")
    print(f"Share ref ending in 0:  {summary['frac_ref_ends_0']*100:.2f}%")
    print(f"Share hyp ending in 0:  {summary['frac_hyp_ends_0']*100:.2f}%")
    print(
        f"Δ (hyp − ref):          {summary['delta_trailing0_hyp_minus_ref']*100:+.2f} pp"
    )
    print(
        "Among errors: share where hyp ends 0 but ref does not "
        f"(round-off bias): {summary['frac_errors_hyp_ends0_when_ref_not']*100:.2f}%"
    )
    print()
    print("--- Order / permutation ---")
    print(
        "Among errors: share pure anagram (same digit multiset, wrong order): "
        f"{summary['frac_errors_anagram']*100:.2f}%"
    )
    print()
    print("--- Edit ops (all samples) ---")
    e = summary["edit_totals"]
    print(
        f"substitutions: {e['substitutions']}  insertions: {e['insertions']}  "
        f"deletions: {e['deletions']}"
    )
    print()
    print("--- Error categories (share of errors) ---")
    cats = summary["error_categories_share_of_errors"]
    if not cats:
        print("  (no errors)")
    else:
        for k, v in cats.items():
            print(f"  {k:22s} {v*100:6.2f}%")
    print()
    print("--- Mean CER by reference length ---")
    for L, d in sorted(summary["by_ref_length"].items()):
        print(
            f"  len {L}: n={int(d['n'])}  mean_CER={d['mean_cer']*100:.3f}%  "
            f"exact={d['exact_rate']*100:.2f}%"
        )
    print()
    print("--- Prefix / suffix stability (on errors) ---")
    print(
        f"Mean common prefix length:  {summary['on_errors_mean_lcp_len']:.2f} chars"
    )
    print(
        f"Mean common suffix length:  {summary['on_errors_mean_lcsuf_len']:.2f} chars"
    )


def save_artifacts(
    rows: Sequence[ErrorRow],
    summary: dict[str, Any],
    out_dir: str | Path,
    top_k_subs: int = 30,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in rows])
    df.to_csv(out / "per_utterance.csv", index=False)
    sub_c = aggregate_substitutions(rows, only_errors=True)
    sub_df = pd.DataFrame(
        [(a, b, c) for (a, b), c in sub_c.most_common(top_k_subs)],
        columns=["ref_chunk", "hyp_chunk", "count"],
    )
    sub_df.to_csv(out / "substitutions_top.csv", index=False)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def _trailing_zero_run(n: int) -> int:
    """How many trailing decimal zeros (e.g. 1200 -> 2)."""
    if n == 0:
        return 1
    c = 0
    while n % 10 == 0:
        c += 1
        n //= 10
    return c


def summarize_test_submission(transcriptions: Sequence[int | str]) -> dict[str, Any]:
    """
    Reference-free QA for a submission CSV (test): digit length, trailing zeros,
    last-digit distribution, round-number mass, duplicates. Compare informally to
    ~10% per last digit if «uniform» on residues (train is ~uniform on last digit).
    """
    vals: list[int] = []
    for x in transcriptions:
        vals.append(int(x))
    n = len(vals)
    s = [str(v) for v in vals]
    lens = [len(t) for t in s]
    lc = Counter(lens)
    ends0 = sum(1 for v in vals if v % 10 == 0)
    ends00 = sum(1 for v in vals if v % 100 == 0)
    dup_ct = n - len(set(vals))
    last_d = [v % 10 for v in vals]
    last_hist = Counter(last_d)
    tz_run = [_trailing_zero_run(v) for v in vals]
    tz_hist = Counter(tz_run)
    # bucket long zero tails
    tz_buck = {"0": 0, "1": 0, "2": 0, "3": 0, "4+": 0}
    for t in tz_run:
        if t == 0:
            tz_buck["0"] += 1
        elif t == 1:
            tz_buck["1"] += 1
        elif t == 2:
            tz_buck["2"] += 1
        elif t == 3:
            tz_buck["3"] += 1
        else:
            tz_buck["4+"] += 1

    def frac(pred: Any) -> float:
        return sum(1 for v in vals if pred(v)) / n if n else 0.0

    mult10 = frac(lambda v: v % 10 == 0)
    mult100 = frac(lambda v: v % 100 == 0)
    mult1k = frac(lambda v: v % 1000 == 0)
    mult10k = frac(lambda v: v % 10000 == 0)
    # first digit (Benford-ish sanity, not a target distribution)
    first_d: list[int] = []
    for t in s:
        first_d.append(int(t[0]))
    first_hist = Counter(first_d)

    expected_last = 0.1
    last_dev = {
        str(d): abs(last_hist.get(d, 0) / n - expected_last) if n else 0.0
        for d in range(10)
    }
    max_last_dev = max(last_dev.values()) if n else 0.0
    dominant_last = max(range(10), key=lambda d: last_hist.get(d, 0)) if n else 0
    anomalies: list[str] = []
    if n and mult10 > 0.25:
        anomalies.append(f"high_share_ends_0 ({mult10*100:.1f}% > 25%)")
    if n and max_last_dev > 0.08:
        anomalies.append(
            f"skewed_last_digit (max |p_d−10%|={max_last_dev*100:.1f}%, peak digit {dominant_last})"
        )
    if n and dup_ct > n * 0.5:
        anomalies.append(f"many_duplicate_values ({dup_ct} extra rows vs unique)")

    return {
        "n": n,
        "n_unique_values": len(set(vals)),
        "min": min(vals) if vals else 0,
        "max": max(vals) if vals else 0,
        "mean": sum(vals) / n if n else 0.0,
        "median": int(pd.Series(vals).median()) if n else 0,
        "frac_ends_0": mult10,
        "frac_ends_00": mult100,
        "frac_mult_1000": mult1k,
        "frac_mult_10000": mult10k,
        "duplicate_value_rows": dup_ct,
        "digit_len_hist": {str(k): int(lc[k]) for k in sorted(lc)},
        "last_digit_hist": {str(k): int(last_hist.get(k, 0)) for k in range(10)},
        "last_digit_max_deviation_from_10pct": max_last_dev,
        "trailing_zero_run_hist": {str(k): int(tz_hist[k]) for k in sorted(tz_hist)},
        "trailing_zero_run_buckets": tz_buck,
        "first_digit_hist": {str(k): int(first_hist.get(k, 0)) for k in sorted(first_hist)},
        "anomaly_hints": anomalies,
    }


def print_test_submission_report(summary: dict[str, Any]) -> None:
    print("=== Test submission (no reference) — distribution QA ===\n")
    print(f"Rows: {summary['n']}  |  unique values: {summary.get('n_unique_values', '—')}")
    print(f"Range: {summary['min']} … {summary['max']}")
    print(f"Mean / median: {summary['mean']:.1f} / {summary['median']}")
    hints = summary.get("anomaly_hints") or []
    if hints:
        print("\n--- Heuristic flags ---")
        for h in hints:
            print(f"  ! {h}")
    print()
    print("--- Digit length (count) ---")
    for k, v in summary["digit_len_hist"].items():
        print(f"  len {k}: {v}")
    print()
    print("--- Last digit distribution (expect ~10% each if uniform on 0–9) ---")
    lh = summary.get("last_digit_hist") or {}
    n = summary["n"] or 1
    for d in range(10):
        c = int(lh.get(str(d), 0))
        p = c / n * 100
        bar = "#" * int(round(p / 2))
        print(f"  {d}: {p:5.1f}% ({c:4d}) {bar}")
    dev = summary.get("last_digit_max_deviation_from_10pct")
    if dev is not None:
        print(f"  max |share−10%|: {dev*100:.2f} pp")
    print()
    print("--- Trailing zero runs (decimal) ---")
    tb = summary.get("trailing_zero_run_buckets") or {}
    print(
        "  k=0 (last digit ≠0): "
        f"{tb.get('0', 0)}  |  k=1 (…d0): {tb.get('1', 0)}  |  "
        f"k=2 (…00): {tb.get('2', 0)}  |  k=3: {tb.get('3', 0)}  |  k≥4: {tb.get('4+', 0)}"
    )
    tr = summary.get("trailing_zero_run_hist") or {}
    if tr:
        print("  full hist (k → count):", dict(sorted(tr.items(), key=lambda x: int(x[0]))))
    print()
    print("--- Round multiples ---")
    print(f"  % ÷10:    {summary['frac_ends_0']*100:.2f}%")
    print(f"  % ÷100:   {summary['frac_ends_00']*100:.2f}%")
    print(f"  % ÷1000:  {summary.get('frac_mult_1000', 0)*100:.2f}%")
    print(f"  % ÷10000: {summary.get('frac_mult_10000', 0)*100:.2f}%")
    print()
    fh = summary.get("first_digit_hist") or {}
    if fh:
        print("--- First digit (sanity only; not uniform 1–9) ---")
        for k in sorted(fh, key=lambda x: int(x)):
            c = fh[k]
            print(f"  {k}: {c/n*100:.1f}%")
    print()
    print("--- Duplicates ---")
    print(
        f"Rows − unique values: {summary['duplicate_value_rows']} "
        "(same integer on different files)"
    )
