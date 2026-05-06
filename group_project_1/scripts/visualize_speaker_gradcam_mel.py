#!/usr/bin/env python3
"""
Compare log-mel **before** vs **after** Grad-CAM-driven masking (speaker CNN).

Picks **short numbers** (default: transcription ≤ 99) from train.csv, same log-mel as
``train_speaker_mel_cnn.py``, Grad-CAM on predicted class, then PNGs:

- ``*_panels.png``: rows = log-mel [+ optional CMVN] + linear mel; cols = feature / saliency / overlay
- ``*_mask_compare.png``: log-mel | masked (seed s) | masked (seed s+1000)

Requires: ``pip install matplotlib``

Example::

  python scripts/visualize_speaker_gradcam_mel.py \\
    --speaker-ckpt outputs/speaker_mel_cnn/speaker_mel_cnn_best.pt \\
    --out-dir outputs/gradcam_viz --num-samples 4 --with-cmvn
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as e:
    raise SystemExit("matplotlib required: pip install matplotlib\n" + str(e)) from e

import pandas as pd
import torch

from russian_numbers.audio import build_mel_transform, build_resampler, waveform_to_log_mel
from russian_numbers.config import data_root
from russian_numbers.dataset import torchaudio_load_mono
from russian_numbers.feat_gpu import utterance_cmvn_log_mel
from russian_numbers.speaker_saliency_mask import (
    grad_cam_map,
    load_speaker_cnn,
    probabilistic_mask_from_C,
)


def load_log_mel_row(
    row: pd.Series,
    data_root_p: Path,
    mel_tfm: torch.nn.Module,
    resamplers: dict[tuple[int, int], torch.nn.Module | None],
    target_sr: int,
) -> torch.Tensor:
    path = data_root_p / row["filename"]
    wav, file_sr = torchaudio_load_mono(path)
    sr = int(file_sr)
    key = (sr, target_sr)
    if key not in resamplers:
        resamplers[key] = build_resampler(sr, target_sr)
    rs = resamplers[key]
    log_mel = waveform_to_log_mel(wav, sr, target_sr, mel_tfm, rs)
    return log_mel.squeeze(0).float()


def mask_from_C_seeded(C: torch.Tensor, seed: int) -> torch.Tensor:
    with torch.random.fork_rng(devices=[C.device], enabled=True):
        torch.manual_seed(seed)
        return probabilistic_mask_from_C(C)


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speaker-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "gradcam_viz"))
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument(
        "--max-number",
        type=int,
        default=99,
        help="Rows with int(transcription) <= this.",
    )
    p.add_argument("--seed", type=int, default=42, help="First mask seed (second uses +1000).")
    p.add_argument(
        "--with-cmvn",
        action="store_true",
        help="Add a row for utterance-CMVN log-mel (ASR --utterance-cmvn style).",
    )
    args = p.parse_args()

    dr = Path(args.data_root or data_root())
    ckpt_path = Path(args.speaker_ckpt)
    if not ckpt_path.is_file():
        raise SystemExit(f"Missing --speaker-ckpt: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, meta = load_speaker_cnn(str(ckpt_path), device)
    idx2spk = meta.get("idx2spk", [f"c{i}" for i in range(int(meta.get("num_classes", 6)))])

    train_df = pd.read_csv(dr / "train.csv").copy()
    train_df["_n"] = train_df["transcription"].astype(int)
    short = train_df[train_df["_n"] <= int(args.max_number)].copy()
    short["_slen"] = short["_n"].astype(str).str.len()
    short = short.sort_values(["_slen", "_n"]).head(int(args.num_samples))

    if len(short) == 0:
        raise SystemExit(f"No rows with transcription <= {args.max_number}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mel_tfm = build_mel_transform(16_000, 80)
    resamplers: dict[tuple[int, int], torch.nn.Module | None] = {}

    for si, (_, row) in enumerate(short.iterrows()):
        mel_cpu = load_log_mel_row(row, dr, mel_tfm, resamplers, 16_000)
        mel = mel_cpu.to(device)

        with torch.enable_grad():
            C = grad_cam_map(clf, mel)
        with torch.no_grad():
            logits, _ = clf(mel.unsqueeze(0).unsqueeze(0))
        pred = int(logits.argmax(-1).item())
        pred_name = idx2spk[pred] if pred < len(idx2spk) else str(pred)

        masked1 = mel * mask_from_C_seeded(C, int(args.seed))
        masked2 = mel * mask_from_C_seeded(C, int(args.seed) + 1000)

        rows_spec: list[tuple[str, torch.Tensor]] = [("log-mel (speaker CNN input)", mel)]
        if args.with_cmvn:
            mel_cmvn = utterance_cmvn_log_mel(mel.unsqueeze(0)).squeeze(0)
            rows_spec.append(("log-mel + utterance CMVN", mel_cmvn))
        rows_spec.append(("linear mel (exp, clamp 10)", torch.clamp(torch.exp(mel), max=10.0)))

        nrows = len(rows_spec)
        fig, axes = plt.subplots(nrows, 3, figsize=(14, 3.6 * nrows), constrained_layout=True)
        if nrows == 1:
            axes = np.array([axes])
        c_np = _to_numpy(C)

        for ri, (title, Z) in enumerate(rows_spec):
            z = _to_numpy(Z)
            ax0, ax1, ax2 = axes[ri]
            im0 = ax0.imshow(z, aspect="auto", origin="lower", cmap="magma")
            ax0.set_title(f"{title}\n#={row['transcription']} spk={row['spk_id']}")
            ax0.set_ylabel("mel bin")
            plt.colorbar(im0, ax=ax0, fraction=0.046)

            im1 = ax1.imshow(c_np, aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=1)
            ax1.set_title(f"Grad-CAM C (pred→{pred_name})")
            plt.colorbar(im1, ax=ax1, fraction=0.046)

            lo, hi = float(z.min()), float(z.max())
            z_n = (z - lo) / (hi - lo + 1e-8)
            rgb = plt.cm.jet(c_np)[:, :, :3]
            ov = 0.55 * z_n[..., None] + 0.45 * rgb
            ax2.imshow(np.clip(ov, 0, 1), aspect="auto", origin="lower")
            ax2.set_title("overlay: norm(row) + jet(C)")

        fig2, axm = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        axm[0].imshow(_to_numpy(mel), aspect="auto", origin="lower", cmap="magma")
        axm[0].set_title(f"log-mel (no mask)\n#={row['transcription']}")
        axm[1].imshow(_to_numpy(masked1), aspect="auto", origin="lower", cmap="magma")
        axm[1].set_title(f"after mask seed={args.seed}")
        axm[2].imshow(_to_numpy(masked2), aspect="auto", origin="lower", cmap="magma")
        axm[2].set_title(f"after mask seed={args.seed + 1000}")
        for a in axm:
            a.set_ylabel("mel bin")

        stem = f"sample{si:02d}_n{row['transcription']}_{row['spk_id']}"
        fig.savefig(out_dir / f"{stem}_panels.png", dpi=140)
        fig2.savefig(out_dir / f"{stem}_mask_compare.png", dpi=140)
        plt.close(fig)
        plt.close(fig2)
        print(f"wrote {stem}_panels.png, {stem}_mask_compare.png")

    print(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
