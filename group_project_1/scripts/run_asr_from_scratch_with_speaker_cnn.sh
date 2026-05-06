#!/usr/bin/env bash
# Train MelSpkIdCNN (best by dev_in_acc) → FastConformer+BPE ASR from scratch with saliency aug.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${KAGGLE_NUMBERS_PYTHON:-}" ]]; then
  PY="$KAGGLE_NUMBERS_PYTHON"
elif [[ -x "/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/.venv/bin/python" ]]; then
  PY="/home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/.venv/bin/python"
else
  PY="python3"
fi

SPEAKER_EPOCHS="${SPEAKER_EPOCHS:-15}"
SPEAKER_BS="${SPEAKER_BS:-256}"
# Speaker script defaults to GPU batched mel on CUDA. SPEAKER_FAST_GPU=1 adds RAM preload + many workers (good on H200 / local cache).
SPEAKER_NUM_WORKERS="${SPEAKER_NUM_WORKERS:-0}"
SPEAKER_FAST_GPU="${SPEAKER_FAST_GPU:-0}"
SPEAKER_EXTRA=()
[[ "${SPEAKER_FAST_GPU}" == "1" ]] && SPEAKER_EXTRA+=(--fast-gpu)
SPEAKER_OUT="${SPEAKER_OUT:-$ROOT/outputs/speaker_mel_cnn/speaker_mel_cnn_best.pt}"

ASR_EPOCHS="${ASR_EPOCHS:-45}"
# H200-class GPU: try ASR_BS=768–1536 and ASR_FAST_GPU=1 (RAM preload kills repeated NFS reads).
ASR_BS="${ASR_BS:-256}"
ASR_WORKERS="${ASR_WORKERS:-8}"
ASR_FAST_GPU="${ASR_FAST_GPU:-0}"
ASR_EXTRA=()
[[ "${ASR_FAST_GPU}" == "1" ]] && ASR_EXTRA+=(--fast-gpu)

echo "== Speaker CNN (checkpoint = best dev_in_acc) → $SPEAKER_OUT"
"$PY" scripts/train_speaker_mel_cnn.py \
  --epochs "$SPEAKER_EPOCHS" \
  --batch-size "$SPEAKER_BS" \
  --num-workers "$SPEAKER_NUM_WORKERS" \
  --out "$SPEAKER_OUT" \
  "${SPEAKER_EXTRA[@]}"

echo "== ASR from scratch (no --resume / --init), OOD augs + saliency"
"$PY" scripts/train_conformer_bpe.py \
  --epochs "$ASR_EPOCHS" \
  --batch-size "$ASR_BS" \
  --num-workers "$ASR_WORKERS" \
  --aug-ood \
  --saliency-speaker-ckpt "$SPEAKER_OUT" \
  --saliency-mask-p "${SALIENCY_MASK_P:-0.1}" \
  --saliency-max-per-batch "${SALIENCY_MAX_PER_BATCH:-12}" \
  "${ASR_EXTRA[@]}"

echo "Done. ASR checkpoint: outputs/checkpoints_conformer/best_conformer_bpe.pt (default dir)"
