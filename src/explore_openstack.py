"""Explore the OpenStack logs: how labels work and how many cases there are.

Run: python -m src.explore_openstack
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path("data/raw/openstack")
REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
UUID_PATTERN = re.compile(UUID)
# A VM is written as "[instance: ID]", "/servers/ID" or "for instance ID".
VM_PATTERN = re.compile(rf"(?:\[instance: |/servers/|for instance )({UUID})")
# source file, date, time, process id, level, component, message
LINE_PATTERN = re.compile(r"^\S+ (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d\.\d+) \d+ ([A-Z]+) (\S+) ")

BLUE, RED = "#2a78d6", "#e34948"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def vm_ids(line):
    """Return the set of VM IDs mentioned in one log line."""
    return set(VM_PATTERN.findall(line))


def read_labels(path):
    """Return the abnormal VM IDs listed in the label file."""
    return set(UUID_PATTERN.findall(path.read_text(errors="replace")))


def scan(log_paths):
    """Read each log once. Return one row per file and one row per VM per file."""
    files, vms = [], []
    for path in log_paths:
        lines = unparsed = with_vm = 0
        levels, per_vm = Counter(), Counter()
        first = last = None
        with open(path, errors="replace") as file:
            for line in file:
                if not line.strip():
                    continue
                lines += 1
                match = LINE_PATTERN.match(line)
                if match:
                    stamp = f"{match[1]} {match[2]}"
                    first = min(first or stamp, stamp)
                    last = max(last or stamp, stamp)
                    levels[match[3]] += 1
                else:
                    unparsed += 1
                ids = vm_ids(line)
                with_vm += bool(ids)
                per_vm.update(ids)
        files.append({"file": path.name, "lines": lines, "lines_with_vm": with_vm,
                      "vms": len(per_vm), "unparsed": unparsed, "first": first,
                      "last": last, "levels": dict(levels)})
        vms += [{"file": path.name, "vm": vm, "lines": n} for vm, n in per_vm.items()]
    return pd.DataFrame(files), pd.DataFrame(vms, columns=["file", "vm", "lines"])


def style(ax, title):
    """Give every chart the same clean look."""
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / name, dpi=150)
    plt.close(fig)


def bar_chart(names, values, colors, title, xlabel, name):
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.55 * len(names)))
    bars = ax.barh(names, values, color=colors, height=0.5)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=4, color=INK)
    ax.margins(x=0.12)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlabel(xlabel, color=MUTED)
    style(ax, title)
    save(fig, name)


def lines_per_vm_chart(totals):
    """Show how many log lines each VM has, with abnormal VMs marked."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(totals.loc[~totals.abnormal, "lines"], bins=40, color=BLUE,
            edgecolor="white", label="Normal VMs")
    marked = totals.loc[totals.abnormal, "lines"]
    ax.scatter(marked, [0.05] * len(marked), color=RED, marker="v", s=90, zorder=5,
               edgecolor="white", transform=ax.get_xaxis_transform(),
               label="Abnormal VMs (one marker each)")
    ax.set_xlabel("Log lines per VM", color=MUTED)
    ax.set_ylabel("Number of normal VMs", color=MUTED)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, labelcolor=INK)
    style(ax, "Log lines per VM")
    save(fig, "03_lines_per_vm.png")


def main():
    log_paths = sorted(DATA_DIR.rglob("*.log"))
    label_paths = sorted(DATA_DIR.rglob("*label*"))
    if not log_paths or len(label_paths) != 1:
        found = sorted(p.name for p in DATA_DIR.rglob("*") if p.is_file())
        sys.exit(f"Problem: expected log files and one label file. Found: {found}")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Label file: {label_paths[0].name} ===")
    print(label_paths[0].read_text(errors="replace").strip())

    labelled = read_labels(label_paths[0])
    files, vms = scan(log_paths)
    vms["abnormal"] = vms.vm.isin(labelled)
    totals = vms.groupby("vm").agg(lines=("lines", "sum"), files=("file", "nunique"),
                                   abnormal=("abnormal", "first")).reset_index()

    print("\n=== Files ===")
    print(files.drop(columns="levels").to_string(index=False))
    print("\n=== Log levels ===")
    for row in files.itertuples():
        print(f"{row.file}: {row.levels}")
    print("\n=== VMs in each file ===")
    print(vms.groupby("file").abnormal.agg(vms="size", abnormal="sum").to_string())

    abnormal = int(totals.abnormal.sum())
    summary = {
        "log_lines": int(files.lines.sum()),
        "lines_with_vm": int(files.lines_with_vm.sum()),
        "vms_total": len(totals),
        "vms_normal": len(totals) - abnormal,
        "vms_abnormal": abnormal,
        "abnormal_percent": round(100 * abnormal / len(totals), 2),
        "labelled_ids_not_in_logs": len(labelled - set(totals.vm)),
        "vms_in_more_than_one_file": int((totals.files > 1).sum()),
    }
    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\n=== Log lines per VM ===")
    print(totals.groupby("abnormal").lines.describe().round(1).to_string())
    print("\n=== Abnormal VMs ===")
    print(totals[totals.abnormal].to_string(index=False))

    (REPORT_DIR / "openstack_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    bar_chart(files.file, files.lines, BLUE, "Log lines in each file", "Log lines",
              "01_lines_per_file.png")
    bar_chart(["Normal", "Abnormal"], [summary["vms_normal"], abnormal], [BLUE, RED],
              "Normal and abnormal VMs", "Number of VMs", "02_vm_labels.png")
    lines_per_vm_chart(totals)
    print(f"\nSaved 3 charts in {FIGURE_DIR}")


if __name__ == "__main__":
    main()
