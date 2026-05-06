from __future__ import annotations

import torch
import torchaudio.models as tam
from torch import nn

try:
    from torchaudio.models.conformer import Conformer as _TorchaudioConformer
except ImportError:  # pragma: no cover
    _TorchaudioConformer = tam.Conformer


class ConformerCompileSafe(_TorchaudioConformer):
    """
    Drop-in replacement for ``torchaudio.models.Conformer`` whose forward avoids
    ``lengths.max().item()`` when building the attention padding mask (see
    ``torchaudio.models.conformer._lengths_to_padding_mask``). That ``.item()``
    forces Dynamo graph breaks and makes ``torch.compile`` painfully slow.

    Mask uses the padded time dimension ``input.size(1)`` (must match collate
    padding: ``T >= lengths.max()``), same boolean mask as upstream for valid batches.
    """

    def forward(
        self, input: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, T, _ = input.shape
        t_idx = torch.arange(
            T, device=lengths.device, dtype=lengths.dtype
        ).view(1, T).expand(batch_size, T)
        encoder_padding_mask = t_idx >= lengths.unsqueeze(1)
        x = input.transpose(0, 1)
        for layer in self.conformer_layers:
            x = layer(x, encoder_padding_mask)
        return x.transpose(0, 1), lengths


def _pool2d_time_length(t: int) -> int:
    """MaxPool2d(2,2) length."""
    return max(1, t // 2)


def mel_lengths_to_encoder_lengths(mel_lens: torch.Tensor) -> torch.Tensor:
    """Two MaxPool(2) after convs with stride 1: time shrinks by 4."""
    out = mel_lens.clone()
    out = torch.clamp(out // 2, min=1)
    out = torch.clamp(out // 2, min=1)
    return out


def mask_log_mel_padding(mel: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
    """
    Zero log-mel columns past each utterance's valid frame count.

    Batched mel is padded to ``T_max``; tail columns are silence/padding but still pass
    through VGG subsampling and can leak into attended encoder steps, often biasing
    digit CTC toward a trailing ``0``. Same ``0`` fill as SpecAugment time masks in
    ``dataset_bpe`` / ``LogMelGpu``.
    """
    if mel.dim() != 3:
        return mel
    B, _, T = mel.shape
    le = torch.clamp(mel_lens.to(device=mel.device, dtype=torch.long), max=T)
    t_ix = torch.arange(T, device=mel.device, dtype=torch.long).view(1, T).expand(B, T)
    pad = t_ix >= le.unsqueeze(1)
    return mel.clone().masked_fill(pad.unsqueeze(1), 0.0)


class MelVGGSubsampling(nn.Module):
    """
    VGG-like 2 Conv2d + 2 MaxPool (ESPnet-style): strong time downsampling (x4).
    Input: (B, n_mels, T). Output: (B, T', d_model).
    """

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.n_mels = n_mels
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        freq_out = max(1, n_mels // 4)
        in_lin = 128 * freq_out
        self.proj = nn.Linear(in_lin, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, F, T) -> (B, 1, F, T)
        x = x.unsqueeze(1)
        x = self.conv(x)
        b, c, f, tt = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, tt, c * f)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class FastConformerCTC(nn.Module):
    """
    Fast-Conformer-style stack: heavy subsampling + torchaudio Conformer encoder + CTC head.
    Logits shape (B, T', num_classes) where num_classes = |labels| + 1, blank index = last.
    """

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 144,
        num_heads: int = 4,
        ffn_dim: int = 512,
        num_layers: int = 8,
        depthwise_conv_kernel_size: int = 15,
        dropout: float = 0.12,
        num_tokens: int = 512,
    ):
        super().__init__()
        self.blank_index = num_tokens
        self.num_tokens = num_tokens
        self.subsample = MelVGGSubsampling(n_mels, d_model)
        self.encoder = ConformerCompileSafe(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
            use_group_norm=False,
            convolution_first=False,
        )
        self.head = nn.Linear(d_model, num_tokens + 1)
        self.encoder_dropout = nn.Dropout(dropout)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        mel: (B, n_mels, T), lengths: (B,) mel-frame lengths.
        Returns logits (B, T', num_tokens+1), encoder lengths (B,).
        """
        mel = mask_log_mel_padding(mel, lengths)
        x = self.subsample(mel)
        enc_lens = mel_lengths_to_encoder_lengths(lengths.to(x.device))
        enc_lens = torch.clamp(enc_lens, max=x.size(1))
        x, enc_lens = self.encoder(x, enc_lens)
        x = self.encoder_dropout(x)
        logits = self.head(x)
        return logits, enc_lens


class FastConformerBpeDigitCTC(nn.Module):
    """
    Shared MelVGG + Conformer encoder; two CTC heads on the same time grid:
    BPE (|V|+1 classes, blank last) and digits (11 classes, blank index 10, same as ``DigitCTC``).

    If ``coupled_heads`` is True, logits interact each frame: a **preview** BPE linear produces
    context for the digit head; digit logits produce context for the **final** BPE linear.
    Both CTC losses backprop through the full chain so lexical and digit hypotheses constrain
    each other (unlike two independent linears on ``x``).
    """

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 144,
        num_heads: int = 4,
        ffn_dim: int = 512,
        num_layers: int = 8,
        depthwise_conv_kernel_size: int = 15,
        dropout: float = 0.12,
        num_tokens: int = 512,
        coupled_heads: bool = False,
        bpe_ctx_dim: int = 32,
        digit_ctx_dim: int = 16,
    ):
        super().__init__()
        self.blank_index_bpe = num_tokens
        self.blank_index_digit = 10
        self.num_tokens = num_tokens
        self.coupled_heads = coupled_heads
        self.subsample = MelVGGSubsampling(n_mels, d_model)
        self.encoder = ConformerCompileSafe(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
            use_group_norm=False,
            convolution_first=False,
        )
        self.encoder_dropout = nn.Dropout(dropout)
        if coupled_heads:
            c_b = bpe_ctx_dim
            c_d = digit_ctx_dim
            v1 = num_tokens + 1
            self.head_bpe_pre = nn.Linear(d_model, v1)
            self.ctx_bpe_for_digit = nn.Sequential(
                nn.Linear(v1, c_b),
                nn.Tanh(),
            )
            self.head_digit = nn.Linear(d_model + c_b, 11)
            self.ctx_digit_for_bpe = nn.Sequential(
                nn.Linear(11, c_d),
                nn.Tanh(),
            )
            self.head_bpe = nn.Linear(d_model + c_d, v1)
        else:
            self.head_bpe = nn.Linear(d_model, num_tokens + 1)
            self.head_digit = nn.Linear(d_model, 11)

    def forward(
        self, mel: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        mel: (B, n_mels, T), lengths: (B,) mel-frame lengths.
        Returns logits_bpe (B, T', |V|+1), logits_digit (B, T', 11), encoder lengths (B,).
        """
        mel = mask_log_mel_padding(mel, lengths)
        x = self.subsample(mel)
        enc_lens = mel_lengths_to_encoder_lengths(lengths.to(x.device))
        enc_lens = torch.clamp(enc_lens, max=x.size(1))
        x, enc_lens = self.encoder(x, enc_lens)
        x = self.encoder_dropout(x)
        if not self.coupled_heads:
            return self.head_bpe(x), self.head_digit(x), enc_lens
        log_bpe_pre = self.head_bpe_pre(x)
        ctx_b = self.ctx_bpe_for_digit(log_bpe_pre)
        log_digit = self.head_digit(torch.cat([x, ctx_b], dim=-1))
        ctx_d = self.ctx_digit_for_bpe(log_digit)
        log_bpe = self.head_bpe(torch.cat([x, ctx_d], dim=-1))
        return log_bpe, log_digit, enc_lens


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def multitask_coupled_heads_from_ckpt(ckpt: dict) -> bool:
    """True if checkpoint was trained with ``coupled_heads`` (or state dict contains preview head)."""
    if ckpt.get("coupled_heads"):
        return True
    m = ckpt.get("model")
    return isinstance(m, dict) and "head_bpe_pre.weight" in m
