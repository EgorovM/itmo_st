from __future__ import annotations

import torch
from torch import nn


class DigitCTC(nn.Module):
    """
    Conv front-end (stride in time) + BiLSTM + linear classifier for CTC.
    Vocab: digits 0-9 + blank (index 0 = blank by convention in CTCLoss when using blank_first=False — PyTorch uses last as default).
    """

    BLANK = 10
    DIGITS = "0123456789"

    def __init__(
        self,
        n_mels: int = 80,
        conv_channels: tuple[int, ...] = (64, 96, 128, 160, 192),
        lstm_hidden: int = 320,
        lstm_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = n_mels
        for i, c_out in enumerate(conv_channels):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size=3, padding=1),
                    nn.BatchNorm1d(c_out),
                    nn.GELU(),
                )
            )
            if i < len(conv_channels) - 1:
                blocks.append(
                    nn.Sequential(
                        nn.Conv1d(c_out, c_out, kernel_size=3, stride=2, padding=1),
                        nn.BatchNorm1d(c_out),
                        nn.GELU(),
                    )
                )
            c_in = c_out
        self.conv = nn.Sequential(*blocks)
        self.lstm = nn.LSTM(
            input_size=c_in,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, len(self.DIGITS) + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_mels, T)
        h = self.conv(x)
        h = h.transpose(1, 2)
        h, _ = self.lstm(h)
        h = self.dropout(h)
        return self.fc(h)

    @staticmethod
    def mel_frames_to_encoder_frames(mel_len: int) -> int:
        """Output time steps after conv stack (four stride-2 Conv1d)."""
        L = mel_len
        for _ in range(4):
            L = (L + 2 * 1 - 1 * (3 - 1) - 1) // 2 + 1
        return max(L, 1)

    @staticmethod
    def decode_greedy(logits: torch.Tensor) -> list[str]:
        """logits (T, B, C) or (B, T, C) — use (T,B,C) for CTC."""
        if logits.dim() == 3 and logits.shape[0] != logits.shape[1]:
            # assume batch_first (B, T, C)
            logits = logits.transpose(0, 1)
        # (T, B, C)
        pred = logits.argmax(dim=-1)
        T, B = pred.shape
        blank = DigitCTC.BLANK
        out: list[str] = []
        for b in range(B):
            chars: list[str] = []
            prev = -1
            for t in range(T):
                p = int(pred[t, b].item())
                if p != blank and p != prev:
                    chars.append(DigitCTC.DIGITS[p])
                prev = p
            out.append("".join(chars))
        return out


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
