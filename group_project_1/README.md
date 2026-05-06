# Spoken Numbers Recognition (ASR 2026)

Compact CTC ASR (≤5M parameters) for Russian spoken integers. Data and outputs live on shared-longhorn.

## Setup

```bash
cd /home/jovyan/michil-exp/kaggle-russian-numbers
source env-kaggle-russian-numbers.sh   # UV_PROJECT_ENVIRONMENT → …/shared-longhorn/.../kaggle-russian-numbers/.venv
make sync
# или: uv sync
```

IDE Python: `/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/.venv/bin/python`

### KenLM (опционально, beam + LM)

Сборка из исходников как в `asr-decoding`: нужен **cmake** в системе (например `/usr/local/bin/cmake`); `uv` собирает пакет из архива GitHub и кладёт в venv на longhorn.

```bash
source env-kaggle-russian-numbers.sh
make sync-kenlm
# внутри: uv sync --extra kenlm
```

Альтернатива в том же интерпретаторе:  
`pip install https://github.com/kpu/kenlm/archive/master.zip` — по сути то же, что URL в `pyproject.toml`, только через pip.

Для **инструментов командной строки** `lmplz` / `build_binary` после установки пакета смотри `python -c "import kenlm; print(kenlm)"` (Python bindings); бинарники KenLM в отдельном conda/prefix ставятся иначе — для `lm.bin` обычно собирают на машине с `lmplz` и кладут путь в `--kenlm`.

## Data

Default root: `/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers-data` (extract `asr-2026-spoken-numbers-recognition-challenge.zip` there).

Override: `export KAGGLE_NUMBERS_DATA=/path/to/data`.

## Train

```bash
source env-kaggle-russian-numbers.sh
uv run python scripts/train.py --epochs 60 --batch-size 48
```

## Dev metrics & submission

```bash
uv run python scripts/eval_dev.py --checkpoint checkpoints/best.pt
uv run python scripts/predict_test.py --checkpoint checkpoints/best.pt --out submission.csv
```

See `DESIGN.md` and `RESULT.md` for experiments and scores.

## FastConformer + BPE (Russian words → integer)

Targets are `num2words(..., lang="ru")` strings; a whitespace **BPE** tokenizer is trained on train transcriptions plus synthetic integers in \([1, 999999]\). **Post-processing:** `russian_numbers.ru_num_parser` (strict grammar aligned with `num2words` ru) maps text → integer for digit CER / submission.

```bash
source env-kaggle-russian-numbers.sh
cd /home/jovyan/michil-exp/kaggle-russian-numbers
uv run python scripts/prepare_bpe_tokenizer.py --synthetic-lines 350000 --vocab-size 512
# Defaults: AMP + TF32, batch 128, multi-task BPE+digit CTC (--lambda-digit 0.35); use --lambda-digit 0 for BPE-only (RU phrase parser decode).
# Optional --coupled-heads: BPE↔digit per-frame context so both CTC losses share one coupled graph (see DESIGN.md).
uv run python scripts/train_conformer_bpe.py --epochs 45 --batch-size 128 --num-workers 6
# Default augs: SpecAugment×2, speed, gain (pitch **off** by default — slow; enable with `--pitch-shift-p` if needed). `--aug-ood` / `--aug-strong-ood` omit pitch; `--no-augment` for conservative fine-tune.
# eval/predict: --decode auto uses digit-head on multi-task ckpts, else BPE+parser; --decode digits|bpe to force
uv run python scripts/eval_conformer_bpe.py --checkpoint outputs/checkpoints_conformer/best_conformer_bpe.pt
uv run python scripts/predict_conformer_bpe.py --checkpoint outputs/checkpoints_conformer/best_conformer_bpe.pt --out submission_conformer_bpe.csv
```

Optional **KenLM** + beam: Python bindings — `make sync-kenlm` (см. выше); файл `lm.bin` / `.arpa` собирают `lmplz` + `build_binary` из [KenLM](https://github.com/kpu/kenlm) и передают в `--kenlm`.

```bash
uv run python scripts/export_bpe_lm_corpus.py --synthetic-lines 800000
# build lm.bin from the .txt, then:
uv run python scripts/eval_conformer_bpe.py --checkpoint ... --beam --kenlm /path/to/lm.bin
```

On some NFS setups, DataLoader workers can warn on temp cleanup; use `--num-workers 0` if needed.

**Speed (CUDA):** **batched GPU log-mel** (`LogMelGpu`), **prefetch**, **fused AdamW**, WAV via **soundfile** when possible. **`torch.compile`** is **off** by default (less overhead at the start of training); opt in with **`--compile`** if it helps your setup. The encoder is **`ConformerCompileSafe`** (padding mask without `lengths.max().item()`). **`--no-gpu-mel`** forces CPU features.
