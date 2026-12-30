"""The saved detector used by the API: raw log lines in, decisions out."""
import json
from pathlib import Path

import joblib
import torch

from src.models import ForestDetector, LSTMDetector, keyword_scores
from src.parsing import EventParser, group_by_block

MODEL_DIR = Path("models")


class LogDetector:
    def __init__(self, model_dir=MODEL_DIR, model_name=None):
        """Load one model. By default, the best one on validation data."""
        self.info = json.loads((model_dir / "metadata.json").read_text())
        self.name = model_name or self.info["best_model"]
        self.threshold = self.info["thresholds"][self.name]
        if self.name == "keyword_baseline":
            return
        self.parser = EventParser(model_dir / "drain_state.bin")
        if self.name == "isolation_forest":
            self.model = ForestDetector(self.info["vocab_size"])
            self.model.forest = joblib.load(model_dir / "isolation_forest.joblib")
        else:
            self.model = LSTMDetector(self.info["vocab_size"])
            state = torch.load(model_dir / "lstm.pt", weights_only=True)
            self.model.net.load_state_dict(state)

    def score_blocks(self, blocks):
        if self.name == "keyword_baseline":
            return keyword_scores(blocks)
        return self.model.scores([self.parser.encode(block) for block in blocks])

    def predict(self, lines):
        """Return one decision for each block ID found in the lines."""
        blocks = group_by_block(lines)
        if not blocks:
            return []
        scores = self.score_blocks(list(blocks.values()))
        return [{"block_id": block, "label": "abnormal" if s >= self.threshold else "normal",
                 "score": round(float(s), 4), "log_lines": len(records)}
                for (block, records), s in zip(blocks.items(), scores)]
