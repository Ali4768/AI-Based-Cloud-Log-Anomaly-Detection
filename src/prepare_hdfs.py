"""Take a random 10% sample of HDFS blocks, so the project fits on a laptop.

We pick whole blocks, never single lines, so every block keeps all its log
lines. The pick does not look at labels, so the share of failures stays natural.

Run: python -m src.prepare_hdfs
"""
import csv
import io
import json
import re
import sys
import zipfile
import zlib
from pathlib import Path

ARCHIVE = Path("data/raw/HDFS_v1.zip")
OUT_DIR = Path("data/processed")
LOG_OUT = OUT_DIR / "hdfs_sample.log"
LABEL_OUT = OUT_DIR / "hdfs_labels.csv"
SUMMARY_OUT = Path("reports/hdfs_summary.json")
SAMPLE_PERCENT = 10

BLOCK_PATTERN = re.compile(r"blk_-?\d+")


def in_sample(block_id, percent=SAMPLE_PERCENT):
    """Decide by hash, so every run and every computer picks the same blocks."""
    return zlib.crc32(block_id.encode()) % 100 < percent


def member(archive, suffix):
    """Find one file inside the zip by the end of its name."""
    names = [n for n in archive.namelist() if n.endswith(suffix) and "__MACOSX" not in n]
    if len(names) != 1:
        sys.exit(f"Problem: expected one {suffix} in the zip, found {names}")
    return names[0]


def main():
    if not ARCHIVE.exists():
        sys.exit("Problem: run 'python -m src.download_data hdfs' first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open(member(archive, "anomaly_label.csv")) as raw:
            rows = list(csv.DictReader(io.TextIOWrapper(raw, "utf-8")))
        labels = {row["BlockId"]: row["Label"] for row in rows}
        chosen = {block for block in labels if in_sample(block)}

        total_lines = kept_lines = 0
        with archive.open(member(archive, "HDFS.log")) as raw, open(LOG_OUT, "w") as out:
            for line in io.TextIOWrapper(raw, "utf-8", errors="replace"):
                total_lines += 1
                if not chosen.isdisjoint(BLOCK_PATTERN.findall(line)):
                    out.write(line.rstrip("\r\n") + "\n")
                    kept_lines += 1

    with open(LABEL_OUT, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["BlockId", "Label"])
        writer.writerows((block, labels[block]) for block in sorted(chosen))

    summary = {
        "full_log_lines": total_lines,
        "full_blocks": len(labels),
        "full_abnormal_blocks": sum(v == "Anomaly" for v in labels.values()),
        "sample_log_lines": kept_lines,
        "sample_blocks": len(chosen),
        "sample_abnormal_blocks": sum(labels[b] == "Anomaly" for b in chosen),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
