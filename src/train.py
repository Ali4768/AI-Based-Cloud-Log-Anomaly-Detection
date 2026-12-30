"""Train the models, compare them fairly and save the best one.

Rules that prevent data leakage:
1. Blocks are split by time: old blocks for training, new blocks for testing.
2. Drain3 and both models learn from normal training blocks only.
3. Thresholds and the best model are chosen on validation blocks.
4. Test blocks are used once, for the final numbers.

Run: python -m src.train
"""
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src import evaluate
from src.detector import MODEL_DIR, LogDetector
from src.models import ForestDetector, LSTMDetector, keyword_scores
from src.parsing import BLOCK_PATTERN, EventParser, group_by_block

LOG_PATH = Path("data/processed/hdfs_sample.log")
LABEL_PATH = Path("data/processed/hdfs_labels.csv")
REPORT_DIR = Path("reports")
SEED = 42
TIMED_BLOCKS = 500


def split_by_time(blocks):
    """60% oldest for training, next 20% for validation, newest 20% for test."""
    order = sorted(blocks, key=lambda block: (blocks[block][0][0], block))
    a, b = int(0.6 * len(order)), int(0.8 * len(order))
    return {"train": order[:a], "validation": order[a:b], "test": order[b:]}


def raw_lines_of(chosen):
    """Read the raw log lines of a few blocks, for the response time test."""
    lines = {block: [] for block in chosen}
    with open(LOG_PATH) as file:
        for line in file:
            for block in set(BLOCK_PATTERN.findall(line)) & lines.keys():
                # Keep one block ID per line, so each request holds exactly one block.
                lines[block].append(BLOCK_PATTERN.sub(block, line))
    return list(lines.values())


def write_markdown(report, path):
    rows = ["| Model | Precision | Recall | F1 | F1 95% range | Response time (median / p95) |",
            "|---|---|---|---|---|---|"]
    for name, r in report["test_results"].items():
        low, high = r["f1_95_range"]
        t = r["response_time"]
        rows.append(f"| {evaluate.NAMES[name]} | {r['precision']:.3f} | {r['recall']:.3f} | "
                    f"{r['f1']:.3f} | {low:.3f} to {high:.3f} | "
                    f"{t['median_ms']:.2f} / {t['p95_ms']:.2f} ms |")
    path.write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    if not LOG_PATH.exists():
        sys.exit("Problem: run 'python -m src.prepare_hdfs' first.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    MODEL_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    print("1. Reading and grouping logs by block")
    labels = pd.read_csv(LABEL_PATH).set_index("BlockId").Label.eq("Anomaly").to_dict()
    with open(LOG_PATH) as file:
        blocks = group_by_block(file, wanted=set(labels))

    split = split_by_time(blocks)
    data = {part: [blocks[b] for b in ids] for part, ids in split.items()}
    truth = {part: np.array([int(labels[b]) for b in ids]) for part, ids in split.items()}
    sizes = {part: {"blocks": len(y), "abnormal": int(y.sum())} for part, y in truth.items()}
    print(json.dumps(sizes, indent=2))
    if min(s["abnormal"] for s in sizes.values()) == 0:
        sys.exit("Problem: a split has no abnormal blocks, so a fair test is not possible.")

    print("2. Learning log templates from normal training blocks")
    normal = [block for block, y in zip(data["train"], truth["train"]) if y == 0]
    # Each different text is needed only once to learn the templates.
    texts = dict.fromkeys(text for block in normal for _, text, _ in block)
    parser = EventParser(MODEL_DIR / "drain_state.bin", fresh=True)
    parser.fit(texts)
    print(f"  {len(parser.templates())} templates")
    pd.Series(parser.templates(), name="template").to_csv(REPORT_DIR / "templates.csv",
                                                           index_label="template_id")
    events = {part: [parser.encode(block) for block in rows] for part, rows in data.items()}
    normal_events = [parser.encode(block) for block in normal]
    normal_validation = [e for e, y in zip(events["validation"], truth["validation"]) if y == 0]

    print("3. Training Isolation Forest")
    start = time.perf_counter()
    forest = ForestDetector(parser.vocab_size, SEED).fit(normal_events)
    forest_seconds = time.perf_counter() - start
    joblib.dump(forest.forest, MODEL_DIR / "isolation_forest.joblib", compress=3)

    print("4. Training LSTM")
    start = time.perf_counter()
    lstm = LSTMDetector(parser.vocab_size, SEED).fit(normal_events, normal_validation)
    lstm_seconds = time.perf_counter() - start
    torch.save(lstm.net.state_dict(), MODEL_DIR / "lstm.pt")

    scorers = {"keyword_baseline": lambda part: keyword_scores(data[part]),
               "isolation_forest": lambda part: forest.scores(events[part]),
               "lstm": lambda part: lstm.scores(events[part])}

    print("5. Choosing thresholds and the best model on validation data")
    thresholds, validation = {}, {}
    for name, score in scorers.items():
        values = score("validation")
        thresholds[name] = evaluate.best_threshold(truth["validation"], values)
        validation[name] = evaluate.measure(truth["validation"], values, thresholds[name])
        print(f"  {name}: validation F1 {validation[name]['f1']:.4f}")
    best = max(("isolation_forest", "lstm"), key=lambda name: validation[name]["f1"])
    (MODEL_DIR / "metadata.json").write_text(json.dumps(
        {"best_model": best, "thresholds": thresholds, "vocab_size": parser.vocab_size},
        indent=2) + "\n")

    print("6. Final test")
    test_scores = {name: score("test") for name, score in scorers.items()}
    results = {name: evaluate.measure(truth["test"], values, thresholds[name])
               for name, values in test_scores.items()}
    picked = np.random.default_rng(SEED).permutation(len(split["test"]))[:TIMED_BLOCKS]
    requests = raw_lines_of([split["test"][i] for i in picked])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for name in results:
        detector = LogDetector(model_name=name)
        results[name]["response_time"] = evaluate.response_time(detector.predict, requests)
    torch.set_num_threads(threads)

    seen = {tuple(e) for e in normal_events}
    report = {
        "dataset": "HDFS_v1 from LogHub, random 10% of blocks",
        "split": sizes,
        "templates": len(parser.templates()),
        "best_model_on_validation": best,
        "thresholds": thresholds,
        "validation_results": validation,
        "test_results": results,
        "training_seconds": {"isolation_forest": round(forest_seconds, 1),
                             "lstm": round(lstm_seconds, 1)},
        "lstm_parameters": sum(p.numel() for p in lstm.net.parameters()),
        "test_normal_blocks_with_a_sequence_seen_in_training": round(float(np.mean(
            [tuple(e) in seen for e, y in zip(events["test"], truth["test"]) if y == 0])), 4),
        "test_abnormal_blocks_with_a_sequence_seen_in_training": round(float(np.mean(
            [tuple(e) in seen for e, y in zip(events["test"], truth["test"]) if y == 1])), 4),
        "machine": f"{platform.system()} {platform.machine()}, Python "
                   f"{platform.python_version()}, PyTorch {torch.__version__}",
    }
    (REPORT_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(report, REPORT_DIR / "results.md")
    evaluate.confusion_chart(results, REPORT_DIR / "figures/04_confusion_matrices.png")
    evaluate.precision_recall_chart(truth["test"], test_scores, results,
                                    REPORT_DIR / "figures/05_precision_recall.png")

    # Look at the mistakes of the best model: which templates are common in them?
    wrong = Counter()
    for sequence, y, s in zip(events["test"], truth["test"], test_scores[best]):
        if (s >= thresholds[best]) != bool(y):
            wrong["missed failures" if y else "false alarms", tuple(sorted(set(sequence)))] += 1
    print(f"\nMost common mistakes of {best} (event numbers in the block):")
    for (kind, kinds), count in wrong.most_common(6):
        print(f"  {count:5d} {kind}: {list(kinds)}")


if __name__ == "__main__":
    main()
