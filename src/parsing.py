"""Turn raw HDFS log lines into sequences of event numbers, one per block."""
import re
from collections import defaultdict
from functools import lru_cache

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

BLOCK_PATTERN = re.compile(r"blk_-?\d+")
# date, time, process id, level, component: message
LINE_PATTERN = re.compile(r"^(\d{6}) (\d{6}) \d+ ([A-Z]+) ([^\s:]+): (.*)$")
ALERT_PATTERN = re.compile(r"exception|error|fail", re.IGNORECASE)

# Replace details that change on every line, so similar lines look the same.
MASKS = [
    (re.compile(r"blk_-?\d+(?:[ ,]+blk_-?\d+)*"), "<BLOCK>"),
    (re.compile(r"(?<!\w)/(?=[A-Za-z_])\S+"), "<PATH>"),
    (re.compile(r"/?\d+\.\d+\.\d+\.\d+(?::\d+)?"), "<IP>"),
    (re.compile(r"(?<![\w<])-?\d+(?!\w)"), "<NUM>"),
]

PAD, UNKNOWN, START, END = 0, 1, 2, 3
FIRST_EVENT = 4


def mask(text):
    for pattern, name in MASKS:
        text = pattern.sub(name, text)
    return text


def split_line(line):
    """Return (time, masked text, is_alert) for one raw log line."""
    match = LINE_PATTERN.match(line)
    if match:
        date, clock, level, component, message = match.groups()
        stamp, text = date + clock, f"{component} {message}"
    else:
        stamp, level, text = "", "", line.strip()
    alert = level in {"WARN", "ERROR", "FATAL"} or bool(ALERT_PATTERN.search(text))
    return stamp, mask(text), alert


def group_by_block(lines, wanted=None):
    """Group lines by block ID. Return {block: [(time, masked text, is_alert), ...]}."""
    blocks = defaultdict(list)
    shared = {}  # keep one copy of each repeated text, to save memory
    for line in lines:
        ids = set(BLOCK_PATTERN.findall(line))
        if wanted is not None:
            ids &= wanted
        if not ids:
            continue
        stamp, text, alert = split_line(line)
        record = (stamp, shared.setdefault(text, text), alert)
        for block in ids:
            blocks[block].append(record)
    return dict(blocks)


class EventParser:
    """Drain3 learns log templates from training text only, and is then frozen."""

    def __init__(self, state_path, fresh=False):
        if fresh:
            state_path.unlink(missing_ok=True)
        elif not state_path.exists():
            raise FileNotFoundError(state_path)
        config = TemplateMinerConfig()
        config.profiling_enabled = False
        config.snapshot_interval_minutes = 10**6  # we save by hand after training
        self.miner = TemplateMiner(FilePersistence(str(state_path)), config=config)
        self._forget_cache()

    def _forget_cache(self):
        self.event_id = lru_cache(maxsize=10_000)(self._event_id)

    def fit(self, texts):
        for text in texts:
            self.miner.add_log_message(text)
        self.miner.save_state("training finished")
        self._forget_cache()

    def _event_id(self, text):
        cluster = self.miner.match(text)
        return UNKNOWN if cluster is None else cluster.cluster_id - 1 + FIRST_EVENT

    def encode(self, records):
        return [self.event_id(text) for _, text, _ in records]

    @property
    def vocab_size(self):
        return FIRST_EVENT + len(self.miner.drain.clusters)

    def templates(self):
        return [c.get_template() for c in
                sorted(self.miner.drain.clusters, key=lambda c: c.cluster_id)]
