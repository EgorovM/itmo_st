"""
Saliency-driven log-mel masking inspired by accent-invariant ASR (Sameti et al.,
arXiv:2510.09528): train a light spectrogram classifier on *speaker* IDs as a
proxy for speaker/accent-specific bands, Grad-CAM w.r.t. the predicted class,
then probabilistically mask high-saliency regions so the ASR sees more
content-like structure.

Train a checkpoint with ``scripts/train_speaker_mel_cnn.py``, then pass
``--saliency-speaker-ckpt`` to ``train_conformer_bpe.py``.
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class MelSpkIdCNN(nn.Module):
    """
    Small 2D CNN on (B, 1, n_mels, T). Returns logits and last conv feature maps
    for Grad-CAM (same spirit as the accent CNN in the paper).
    """

    def __init__(self, n_mels: int = 80, num_classes: int = 6) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.num_classes = num_classes
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.last_conv = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn_last = nn.BatchNorm2d(128)
        self.relu_last = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 1, F, T) log-mel
        returns logits (B, C), conv_act (B, 128, H, W) before GAP.
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        conv = self.relu_last(self.bn_last(self.last_conv(x)))
        pooled = self.gap(conv).flatten(1)
        logits = self.fc(pooled)
        return logits, conv


def grad_cam_map(
    model: MelSpkIdCNN,
    mel_1ft: torch.Tensor,
    *,
    pred_class: int | None = None,
) -> torch.Tensor:
    """
    mel_1ft: (F, T) valid log-mel (no batch), float32, same device as model.
    Returns C (F, T) min-max normalized to [0, 1] (per utterance).
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    x = mel_1ft.detach().unsqueeze(0).unsqueeze(0).float().requires_grad_(True)
    logits, conv = model(x)
    cls = int(logits.argmax(dim=-1).item()) if pred_class is None else int(pred_class)
    conv.retain_grad()
    logits[0, cls].backward(retain_graph=False)
    grads = conv.grad
    assert grads is not None
    acts = conv.detach()[0]
    g = grads[0]
    weights = g.mean(dim=(-2, -1))
    cam = (weights[:, None, None] * acts).sum(dim=0).clamp(min=0.0)
    f_out, t_out = cam.shape
    f_in, t_in = mel_1ft.shape
    cam_up = F.interpolate(
        cam[None, None],
        size=(f_in, t_in),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    cmin = float(cam_up.min().item())
    cmax = float(cam_up.max().item())
    if cmax <= cmin + 1e-8:
        return torch.zeros_like(cam_up)
    return (cam_up - cmin) / (cmax - cmin + 1e-8)


def probabilistic_mask_from_C(C: torch.Tensor) -> torch.Tensor:
    """
    Paper Eq. (1)-(2) style mask on normalized saliency C in [0, 1].
    Returns M with values in {0, 1}, same shape as C; output *= M.
    """
    device, dtype = C.device, C.dtype
    f_dim, t_dim = C.shape
    R = torch.rand(f_dim, t_dim, device=device, dtype=dtype)
    M = torch.ones(f_dim, t_dim, device=device, dtype=dtype)
    salient = C > 0.3
    keep = ~salient
    M[keep] = 1.0
    if not bool(salient.any().item()):
        return M
    ge07 = salient & (C >= 0.7)
    M[ge07] = 0.0
    mid = salient & (C >= 0.5) & (C < 0.7)
    if bool(mid.any().item()):
        p_mid = torch.empty((), device=device, dtype=dtype).uniform_(0.7, 0.9)
        M[mid] = torch.where(R[mid] < p_mid, torch.zeros_like(R[mid]), torch.ones_like(R[mid]))
    low_mid = salient & (C < 0.5)
    if bool(low_mid.any().item()):
        p_lo = torch.empty((), device=device, dtype=dtype).uniform_(0.0, 0.05)
        M[low_mid] = torch.where(R[low_mid] < p_lo, torch.zeros_like(R[low_mid]), torch.ones_like(R[low_mid]))
    return M


@torch.no_grad()
def apply_speaker_saliency_mask_batch(
    log_mel: torch.Tensor,
    mel_lens: torch.Tensor,
    clf: MelSpkIdCNN,
    p_apply: float,
    *,
    training: bool,
    max_per_batch: int | None = None,
) -> torch.Tensor:
    """
    log_mel: (B, F, T) on device; mel_lens: (B,) valid time frames per row.
    Per-row with probability ``p_apply`` (when training), multiply valid region by
    saliency mask. No gradients through ``clf`` into ASR loss.

    If ``max_per_batch`` > 0, at most that many utterances per batch get Grad-CAM
    (random subset among those selected by ``p_apply``), which greatly speeds ASR
    training when batch size is large.
    """
    if not training or p_apply <= 0.0:
        return log_mel
    b, f_b, t_max = log_mel.shape
    device = log_mel.device
    out = log_mel.clone()
    pick = torch.rand(b, device=device) < p_apply
    if not bool(pick.any().item()):
        return log_mel
    idxs = pick.nonzero(as_tuple=False).flatten().tolist()
    idxs = [int(i) for i in idxs]
    cap = int(max_per_batch) if max_per_batch is not None else 0
    if cap > 0 and len(idxs) > cap:
        idxs = random.sample(idxs, cap)
    clf.eval()
    for i in idxs:
        fl = int(min(int(mel_lens[i].item()), t_max))
        if fl < 8:
            continue
        sl = log_mel[i, :, :fl].detach().float()
        with torch.enable_grad():
            cam = grad_cam_map(clf, sl)
        M = probabilistic_mask_from_C(cam)
        out[i, :, :fl] = sl * M.to(dtype=out.dtype)
    return out


def load_speaker_cnn(path: str, device: torch.device) -> tuple[MelSpkIdCNN, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    n_mels = int(ck.get("n_mels", 80))
    n_cls = int(ck["num_classes"])
    m = MelSpkIdCNN(n_mels=n_mels, num_classes=n_cls).to(device)
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    meta = {k: ck[k] for k in ("spk2idx", "idx2spk", "n_mels", "num_classes") if k in ck}
    return m, meta
