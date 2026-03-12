"""
Part 2: Train a simple CNN on Google Speech Commands (YES vs NO binary classification)
with LogMelFilterBanks features. Supports experiments with n_mels and groups parameter.

Usage:
    python train.py                          # default: n_mels=80, groups=1
    python train.py --n_mels 40 --groups 4   # experiment with different settings
    python train.py --run_all_experiments     # run full grid of experiments
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F_torch
from torch.utils.data import DataLoader, Dataset
from torchaudio.datasets import SPEECHCOMMANDS

from melbanks import LogMelFilterBanks


TARGET_CLASSES = ["yes", "no"]
TARGET_SR = 16000
MAX_AUDIO_LEN = 16000  # 1 second at 16kHz


class SpeechCommandsBinary(Dataset):
    """Wraps SPEECHCOMMANDS, filtering to YES/NO only."""

    def __init__(self, subset: str, data_root: str = "./data"):
        self.dataset = SPEECHCOMMANDS(data_root, download=True, subset=subset)
        self.indices = []
        self.labels = []
        for i in range(len(self.dataset)):
            _, _, label, *_ = self.dataset[i]
            if label in TARGET_CLASSES:
                self.indices.append(i)
                self.labels.append(TARGET_CLASSES.index(label))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        waveform, sr, label, *_ = self.dataset[self.indices[idx]]
        if waveform.shape[1] < MAX_AUDIO_LEN:
            waveform = F_torch.pad(waveform, (0, MAX_AUDIO_LEN - waveform.shape[1]))
        else:
            waveform = waveform[:, :MAX_AUDIO_LEN]
        return waveform.squeeze(0), self.labels[idx]


class SimpleCNN(nn.Module):
    """
    Simple 1D CNN for binary classification on mel features.
    Architecture keeps parameters under ~100K.
    """

    def __init__(self, n_mels: int = 80, groups: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, 32, kernel_size=3, padding=1, groups=groups)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1, groups=groups)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, padding=1, groups=groups)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = F_torch.relu(self.bn1(self.conv1(x)))
        x = F_torch.max_pool1d(x, 2)
        x = F_torch.relu(self.bn2(self.conv2(x)))
        x = F_torch.max_pool1d(x, 2)
        x = F_torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_flops(model: nn.Module, input_shape: tuple) -> int:
    """Estimate FLOPs using thop (or fvcore as fallback). Uses a CPU copy to avoid MPS issues."""
    import copy
    model_cpu = copy.deepcopy(model).cpu().float()
    dummy = torch.randn(1, *input_shape, dtype=torch.float32)
    try:
        from thop import profile
        flops, _ = profile(model_cpu, inputs=(dummy,), verbose=False)
        return int(flops)
    except ImportError:
        try:
            from fvcore.nn import FlopCountAnalysis
            flops = FlopCountAnalysis(model_cpu, dummy).total()
            return int(flops)
        except ImportError:
            print("WARNING: Install 'thop' or 'fvcore' for FLOPs calculation. Returning 0.")
            return 0


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for waveforms, labels in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(waveforms)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * waveforms.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for waveforms, labels in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        logits = model(waveforms)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total > 0 else 0.0


class FeatureExtractorWrapper(nn.Module):
    """Wraps LogMelFilterBanks + CNN so we can feed raw waveforms."""

    def __init__(self, n_mels: int = 80, groups: int = 1):
        super().__init__()
        self.mel = LogMelFilterBanks(n_mels=n_mels)
        self.cnn = SimpleCNN(n_mels=n_mels, groups=groups)

    def forward(self, x):
        with torch.no_grad():
            features = self.mel(x)
        return self.cnn(features)


def run_experiment(n_mels: int, groups: int, epochs: int = 20, batch_size: int = 64,
                   lr: float = 1e-3, device_str: str = "auto", data_root: str = "./data"):
    device = torch.device(
        device_str if device_str != "auto"
        else ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"\n{'='*60}")
    print(f"Experiment: n_mels={n_mels}, groups={groups}, device={device}")
    print(f"{'='*60}")

    train_ds = SpeechCommandsBinary("training", data_root)
    val_ds = SpeechCommandsBinary("validation", data_root)
    test_ds = SpeechCommandsBinary("testing", data_root)
    print(f"Dataset sizes — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    mel_layer = LogMelFilterBanks(n_mels=n_mels).to(device)
    model = SimpleCNN(n_mels=n_mels, groups=groups).to(device)

    n_params = count_parameters(model)
    dummy_mel_shape = (n_mels, 101)  # approximate n_frames for 1s audio
    flops = compute_flops(model, dummy_mel_shape)
    print(f"Model parameters: {n_params:,}")
    print(f"Model FLOPs: {flops:,}")
    assert n_params <= 100_000, f"Model has {n_params} params, exceeds 100K limit!"

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "n_mels": n_mels,
        "groups": groups,
        "n_params": n_params,
        "flops": flops,
        "train_loss": [],
        "val_acc": [],
        "epoch_time": [],
    }

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        model.train()
        total_loss = 0.0
        for waveforms, labels in train_loader:
            waveforms, labels = waveforms.to(device), labels.to(device)
            with torch.no_grad():
                features = mel_layer(waveforms)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * waveforms.size(0)

        train_loss = total_loss / len(train_ds)
        epoch_time = time.time() - t0

        model.eval()
        correct = 0
        with torch.no_grad():
            for waveforms, labels in val_loader:
                waveforms, labels = waveforms.to(device), labels.to(device)
                features = mel_layer(waveforms)
                logits = model(features)
                correct += (logits.argmax(1) == labels).sum().item()
        val_acc = correct / len(val_ds)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(epoch_time)

        print(f"  Epoch {epoch:2d}/{epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | time={epoch_time:.2f}s")

    model.eval()
    correct = 0
    with torch.no_grad():
        for waveforms, labels in test_loader:
            waveforms, labels = waveforms.to(device), labels.to(device)
            features = mel_layer(waveforms)
            logits = model(features)
            correct += (logits.argmax(1) == labels).sum().item()
    test_acc = correct / len(test_ds)
    history["test_acc"] = test_acc
    print(f"  Test accuracy: {test_acc:.4f}")

    os.makedirs("results", exist_ok=True)
    fname = f"results/exp_nmels{n_mels}_groups{groups}.json"
    with open(fname, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Saved results to {fname}")

    ckpt_fname = f"results/model_nmels{n_mels}_groups{groups}.pt"
    torch.save(model.state_dict(), ckpt_fname)
    print(f"  Saved model to {ckpt_fname}")

    return history


def run_all_experiments(epochs: int = 20, batch_size: int = 64):
    all_results = []

    for n_mels in [20, 40, 80]:
        res = run_experiment(n_mels=n_mels, groups=1, epochs=epochs, batch_size=batch_size)
        all_results.append(res)

    for groups in [2, 4, 8, 16]:
        res = run_experiment(n_mels=80, groups=groups, epochs=epochs, batch_size=batch_size)
        all_results.append(res)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Train CNN on Speech Commands YES/NO")
    parser.add_argument("--n_mels", type=int, default=80)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--run_all_experiments", action="store_true",
                        help="Run full grid of n_mels and groups experiments")
    args = parser.parse_args()

    if args.run_all_experiments:
        run_all_experiments(epochs=args.epochs, batch_size=args.batch_size)
    else:
        run_experiment(
            n_mels=args.n_mels,
            groups=args.groups,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
            data_root=args.data_root,
        )


if __name__ == "__main__":
    main()
