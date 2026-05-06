from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


def train_bpe_tokenizer(
    lines: list[str],
    out_path: Path,
    vocab_size: int = 512,
    min_frequency: int = 1,
) -> Tokenizer:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<unk>", "<pad>"],
    )
    tokenizer.train_from_iterator(lines, trainer=trainer)
    tokenizer.save(str(out_path))
    return tokenizer


def load_bpe_tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))
