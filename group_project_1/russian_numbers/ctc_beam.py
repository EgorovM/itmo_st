from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer

from russian_numbers.bpe_decode import recover_spaced_ru_for_rus2num
from russian_numbers.model import DigitCTC
from russian_numbers.postprocess import ru_words_to_int, ru_words_to_int_with_ok


def build_pyctc_decoder(
    tokenizer: Tokenizer,
    kenlm_path: str | Path | None,
    alpha: float = 0.55,
    beta: float = 1.2,
):
    from pyctcdecode import build_ctcdecoder

    n = tokenizer.get_vocab_size()
    labels: list[str] = []
    for i in range(n):
        t = tokenizer.id_to_token(i) or ""
        t = t if t else f"#{i}"
        # HuggingFace often uses "<pad>"; pyctcdecode maps that to CTC blank and shrinks
        # the alphabet so len(logits) != len(labels). Rename so blank stays the last class
        # (index n), matching training blank_index=num_tokens.
        if t == "<pad>":
            t = "<|pad|>"
        labels.append(t)
    labels.append("")  # CTC blank — index n, same as nn.CTC blank_index
    kenlm_path = str(kenlm_path) if kenlm_path else None
    return build_ctcdecoder(labels, kenlm_model_path=kenlm_path, alpha=alpha, beta=beta)


@torch.no_grad()
def decode_batch_greedy(
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    blank_index: int,
    tokenizer: Tokenizer,
) -> list[str]:
    """Greedy CTC collapse; logits (B, T, C)."""
    logp = torch.log_softmax(logits, dim=-1).transpose(0, 1).cpu().numpy()
    B = logits.size(0)
    T = logp.shape[0]
    out: list[str] = []
    for b in range(B):
        max_t = int(enc_lens[b].item())
        prev = -1
        ids: list[int] = []
        for t in range(min(T, max_t)):
            p = int(logp[t, b].argmax())
            if p != blank_index and p != prev:
                ids.append(p)
            prev = p
        text = tokenizer.decode(ids, skip_special_tokens=False)
        out.append(text)
    return out


@torch.no_grad()
def decode_batch_greedy_digits(
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    blank: int | None = None,
) -> list[str]:
    """Greedy CTC on digit logits (B, T, 11); blank default ``DigitCTC.BLANK`` (10)."""
    blank = DigitCTC.BLANK if blank is None else blank
    best = logits.float().argmax(dim=-1).cpu().numpy()
    el = enc_lens.cpu().numpy()
    B = logits.size(0)
    T = best.shape[1]
    out: list[str] = []
    for b in range(B):
        max_t = min(int(el[b]), T)
        prev = -1
        chars: list[str] = []
        row = best[b]
        for t in range(max_t):
            p = int(row[t])
            if p != blank and p != prev:
                chars.append(DigitCTC.DIGITS[p])
            prev = p
        out.append("".join(chars))
    return out


@torch.no_grad()
def decode_batch_beam(
    decoder,
    logits: torch.Tensor,
    enc_lens: torch.Tensor,
    tokenizer: Tokenizer | None = None,
    tokenizer_path: str | Path | None = None,
    recover_glue: bool = True,
    beam_width: int = 100,
    nbest_rerank_parse: int = 0,
) -> list[str]:
    """Beam decode; optional *recover_glue* fixes pyctcdecode glued BPE strings for the RU parser."""
    import numpy as np

    logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float32)
    B = logits.size(0)
    out: list[str] = []
    for b in range(B):
        max_t = int(enc_lens[b].item())
        # logits (B, T, C) → pyctcdecode expects (time, num_classes)
        seq = logp[b, :max_t, :]
        if nbest_rerank_parse and tokenizer is not None:
            bw = max(beam_width, nbest_rerank_parse)
            beams = decoder.decode_beams(
                seq,
                beam_width=bw,
                prune_history=False,
            )
            beams = beams[:nbest_rerank_parse]
            best_ru: str | None = None
            best_score = float("-inf")
            for tup in beams:
                raw = tup[0]
                combined = float(tup[4])
                ru = (
                    recover_spaced_ru_for_rus2num(
                        raw, tokenizer, tokenizer_path=tokenizer_path
                    )
                    if recover_glue
                    else raw
                )
                _, ok = ru_words_to_int_with_ok(ru)
                if ok and combined > best_score:
                    best_score = combined
                    best_ru = ru
            if best_ru is not None:
                out.append(best_ru)
                continue
            raw = beams[0][0]
        else:
            raw = decoder.decode(seq, beam_width=beam_width)
        text = raw
        if recover_glue and tokenizer is not None:
            text = recover_spaced_ru_for_rus2num(
                text, tokenizer, tokenizer_path=tokenizer_path
            )
        out.append(text)
    return out


def hyps_to_digit_strings(hyps_ru: list[str]) -> list[str]:
    return [str(ru_words_to_int(h)) for h in hyps_ru]
