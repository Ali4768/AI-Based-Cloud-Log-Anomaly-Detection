"""Metrics and charts for the comparison."""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support)

NAMES = {"keyword_baseline": "Keyword baseline", "isolation_forest": "Isolation Forest",
         "lstm": "LSTM"}
COLORS = {"keyword_baseline": "#52514e", "isolation_forest": "#257de0", "lstm": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e1e0d9"


def best_threshold(truth, scores):
    """Choose the threshold with the best F1. Use validation data only."""
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1]))
    low = thresholds[best - 1] if best > 0 else thresholds[best]
    return float((low + thresholds[best]) / 2)  # halfway to the next lower score


def f1_range(truth, predicted, rounds=1000, seed=42):
    """95% range for F1: repeat the calculation on random re-draws of the test blocks."""
    rng = np.random.default_rng(seed)
    cells = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    tn, fp, fn, tp = rng.multinomial(cells.sum(), cells / cells.sum(), size=rounds).T
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return [round(float(v), 4) for v in np.percentile(f1, [2.5, 97.5])]


def measure(truth, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "f1_95_range": f1_range(truth, predicted),
            "average_precision": round(float(average_precision_score(truth, scores)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def response_time(predict, blocks_of_lines):
    """Time one block at a time, from raw log lines to decision, in milliseconds."""
    for lines in blocks_of_lines[:20]:  # warm up
        predict(lines)
    times = []
    for lines in blocks_of_lines:
        start = time.perf_counter()
        predict(lines)
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3)}


def confusion_chart(results, path):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
    for ax, (name, r) in zip(axes, results.items()):
        cells = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        share = cells / cells.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cells[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else INK, fontsize=12)
        ax.set_xticks([0, 1], ["Normal", "Abnormal"])
        ax.set_yticks([0, 1], ["Normal", "Abnormal"], rotation=90, va="center")
        ax.set_xlabel("Predicted", color=MUTED)
        ax.set_ylabel("Actual", color=MUTED)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_title(NAMES[name], color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def precision_recall_chart(truth, scores, results, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, values in scores.items():
        precision, recall, _ = precision_recall_curve(truth, values)
        ax.plot(recall, precision, color=COLORS[name], linewidth=2, label=NAMES[name],
                drawstyle="steps-post")
        ax.scatter(results[name]["recall"], results[name]["precision"], color=COLORS[name],
                   s=70, edgecolor="white", linewidth=1.5, zorder=5)
    ax.set_xlabel("Recall (share of failures found)", color=MUTED)
    ax.set_ylabel("Precision (share of alarms that are real)", color=MUTED)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.set_title("Precision and recall on the test data (dot = chosen threshold)",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
