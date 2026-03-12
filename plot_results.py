"""
Generate all report plots from experiment JSON results.
Run after `python train.py --run_all_experiments`.
"""

import json
import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np


def load_results(results_dir="results"):
    results = []
    for path in sorted(glob(os.path.join(results_dir, "exp_*.json"))):
        with open(path) as f:
            results.append(json.load(f))
    return results


def plot_train_loss_by_nmels(results, out_dir="plots"):
    """Plot training loss curves for different n_mels values (groups=1)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        if r["groups"] == 1:
            epochs = list(range(1, len(r["train_loss"]) + 1))
            ax.plot(epochs, r["train_loss"], label=f'n_mels={r["n_mels"]}', marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Loss")
    ax.set_title("Training Loss vs Epoch (varying n_mels, groups=1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "train_loss_nmels.png"), dpi=150)
    plt.close()
    print("Saved train_loss_nmels.png")


def plot_val_acc_by_nmels(results, out_dir="plots"):
    """Plot validation accuracy curves for different n_mels values."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        if r["groups"] == 1:
            epochs = list(range(1, len(r["val_acc"]) + 1))
            ax.plot(epochs, r["val_acc"], label=f'n_mels={r["n_mels"]}', marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Validation Accuracy vs Epoch (varying n_mels, groups=1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "val_acc_nmels.png"), dpi=150)
    plt.close()
    print("Saved val_acc_nmels.png")


def plot_test_acc_vs_nmels(results, out_dir="plots"):
    """Bar chart: test accuracy vs n_mels."""
    nmels_results = [r for r in results if r["groups"] == 1]
    nmels_vals = [r["n_mels"] for r in nmels_results]
    test_accs = [r["test_acc"] for r in nmels_results]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(n) for n in nmels_vals], test_accs, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_xlabel("n_mels")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Test Accuracy vs n_mels (groups=1)")
    ax.set_ylim(0.8, 1.0)
    for i, (n, acc) in enumerate(zip(nmels_vals, test_accs)):
        ax.text(i, acc + 0.005, f"{acc:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_acc_vs_nmels.png"), dpi=150)
    plt.close()
    print("Saved test_acc_vs_nmels.png")


def plot_groups_epoch_time(results, out_dir="plots"):
    """Plot average epoch training time vs groups parameter."""
    baseline = [r for r in results if r["n_mels"] == 80 and r["groups"] == 1]
    groups_results = [r for r in results if r["n_mels"] == 80 and r["groups"] > 1]
    all_g = baseline + groups_results
    all_g.sort(key=lambda r: r["groups"])

    groups_vals = [r["groups"] for r in all_g]
    avg_times = [np.mean(r["epoch_time"]) for r in all_g]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(groups_vals, avg_times, marker="o", linewidth=2)
    ax.set_xlabel("Groups")
    ax.set_ylabel("Avg Epoch Time (s)")
    ax.set_title("Average Epoch Training Time vs Groups (n_mels=80)")
    ax.set_xticks(groups_vals)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "epoch_time_vs_groups.png"), dpi=150)
    plt.close()
    print("Saved epoch_time_vs_groups.png")


def plot_groups_params_flops(results, out_dir="plots"):
    """Plot parameters and FLOPs vs groups parameter."""
    baseline = [r for r in results if r["n_mels"] == 80 and r["groups"] == 1]
    groups_results = [r for r in results if r["n_mels"] == 80 and r["groups"] > 1]
    all_g = baseline + groups_results
    all_g.sort(key=lambda r: r["groups"])

    groups_vals = [r["groups"] for r in all_g]
    params = [r["n_params"] for r in all_g]
    flops = [r["flops"] for r in all_g]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(groups_vals, params, marker="s", linewidth=2, color="#4C72B0")
    ax1.set_xlabel("Groups")
    ax1.set_ylabel("Number of Parameters")
    ax1.set_title("Parameters vs Groups")
    ax1.set_xticks(groups_vals)
    ax1.grid(True, alpha=0.3)

    ax2.plot(groups_vals, flops, marker="s", linewidth=2, color="#C44E52")
    ax2.set_xlabel("Groups")
    ax2.set_ylabel("FLOPs")
    ax2.set_title("FLOPs vs Groups")
    ax2.set_xticks(groups_vals)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "params_flops_vs_groups.png"), dpi=150)
    plt.close()
    print("Saved params_flops_vs_groups.png")


def plot_groups_test_acc(results, out_dir="plots"):
    """Plot test accuracy vs groups parameter."""
    baseline = [r for r in results if r["n_mels"] == 80 and r["groups"] == 1]
    groups_results = [r for r in results if r["n_mels"] == 80 and r["groups"] > 1]
    all_g = baseline + groups_results
    all_g.sort(key=lambda r: r["groups"])

    groups_vals = [r["groups"] for r in all_g]
    test_accs = [r["test_acc"] for r in all_g]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(g) for g in groups_vals], test_accs, color="#55A868")
    ax.set_xlabel("Groups")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Test Accuracy vs Groups (n_mels=80)")
    ax.set_ylim(0.8, 1.0)
    for i, (g, acc) in enumerate(zip(groups_vals, test_accs)):
        ax.text(i, acc + 0.005, f"{acc:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "test_acc_vs_groups.png"), dpi=150)
    plt.close()
    print("Saved test_acc_vs_groups.png")


def plot_train_loss_by_groups(results, out_dir="plots"):
    """Plot training loss curves for different groups values (n_mels=80)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    baseline = [r for r in results if r["n_mels"] == 80 and r["groups"] == 1]
    groups_results = [r for r in results if r["n_mels"] == 80 and r["groups"] > 1]
    all_g = baseline + groups_results
    all_g.sort(key=lambda r: r["groups"])

    for r in all_g:
        epochs = list(range(1, len(r["train_loss"]) + 1))
        ax.plot(epochs, r["train_loss"], label=f'groups={r["groups"]}', marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Loss")
    ax.set_title("Training Loss vs Epoch (varying groups, n_mels=80)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "train_loss_groups.png"), dpi=150)
    plt.close()
    print("Saved train_loss_groups.png")


def main():
    os.makedirs("plots", exist_ok=True)
    results = load_results()
    if not results:
        print("No results found in results/. Run `python train.py --run_all_experiments` first.")
        return

    print(f"Loaded {len(results)} experiment results.\n")

    plot_train_loss_by_nmels(results)
    plot_val_acc_by_nmels(results)
    plot_test_acc_vs_nmels(results)
    plot_groups_epoch_time(results)
    plot_groups_params_flops(results)
    plot_groups_test_acc(results)
    plot_train_loss_by_groups(results)

    print("\nAll plots saved to plots/")


if __name__ == "__main__":
    main()
