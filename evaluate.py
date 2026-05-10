"""
evaluate.py — Evaluate and Visualize CNN-GRU Model Results
===========================================================
Generates:
  - Confusion matrix heatmap
  - Accuracy/Loss per fold bar chart
  - Training history curves (if available)

Usage:
    python evaluate.py
"""

import os
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
PLOT_DIR = os.path.join(SCRIPT_DIR, "plots")


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malware'],
                yticklabels=['Benign', 'Malware'])
    plt.title('Overall Confusion Matrix — CNN-GRU 5-Fold CV', fontsize=14)
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_fold_metrics(accuracies, losses, save_path):
    """Plot per-fold accuracy and loss as bar charts."""
    n_folds = len(accuracies)
    folds = [f"Fold {i+1}" for i in range(n_folds)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    bars1 = ax1.bar(folds, accuracies, color='#2196F3', alpha=0.8)
    ax1.axhline(y=np.mean(accuracies), color='red', linestyle='--',
                label=f'Mean: {np.mean(accuracies):.4f}')
    ax1.set_title('Accuracy per Fold', fontsize=14)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_ylim([min(accuracies) - 0.05, 1.0])
    ax1.legend(fontsize=11)
    for bar, val in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    # Loss
    bars2 = ax2.bar(folds, losses, color='#FF5722', alpha=0.8)
    ax2.axhline(y=np.mean(losses), color='red', linestyle='--',
                label=f'Mean: {np.mean(losses):.4f}')
    ax2.set_title('Loss per Fold', fontsize=14)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=11)
    for bar, val in zip(bars2, losses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    plt.suptitle('CNN-GRU — 5-Fold Cross Validation Results', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    results_path = os.path.join(LOG_DIR, "results.txt")
    if not os.path.exists(results_path):
        print("ERROR: results.txt not found! Run train.py first.")
        return

    # Parse results.txt for fold metrics
    accuracies = []
    losses = []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Fold ") and "Accuracy=" in line:
                parts = line.split(",")
                acc = float(parts[0].split("=")[1])
                loss = float(parts[1].split("=")[1])
                accuracies.append(acc)
                losses.append(loss)

    if not accuracies:
        print("ERROR: Could not parse fold results from results.txt")
        return

    print(f"  Loaded {len(accuracies)} fold results")

    # Plot fold metrics
    plot_fold_metrics(
        accuracies, losses,
        os.path.join(PLOT_DIR, "fold_metrics.png")
    )

    print("\n  All plots saved to:", PLOT_DIR)


if __name__ == "__main__":
    main()
