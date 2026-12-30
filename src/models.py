"""Three detectors. Each gives a block a score: higher means more unusual."""
from collections import Counter

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn

from src.parsing import END, PAD, START

MAX_EVENTS = 300  # longer blocks are cut here, to limit memory


def keyword_scores(blocks):
    """Baseline: count the warning, error, exception and failure lines in each block."""
    return np.array([sum(alert for _, _, alert in block) for block in blocks], dtype=float)


def count_features(sequences, vocab_size):
    """One row per block: how many times each event happens."""
    rows = np.zeros((len(sequences), vocab_size), dtype=np.float32)
    for row, sequence in zip(rows, sequences):
        for event, count in Counter(sequence).items():
            row[event] = count
    return rows


class ForestDetector:
    """Isolation Forest: unusual event counts are easy to separate from the rest."""

    def __init__(self, vocab_size, seed=42):
        self.vocab_size = vocab_size
        self.forest = IsolationForest(n_estimators=200, max_samples=2048,
                                      random_state=seed, n_jobs=1)

    def fit(self, sequences):
        self.forest.fit(count_features(sequences, self.vocab_size))
        return self

    def scores(self, sequences):
        return -self.forest.score_samples(count_features(sequences, self.vocab_size))


class NextEventLSTM(nn.Module):
    """Read events in order and guess the next one."""

    def __init__(self, vocab_size, embedding=32, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True)
        self.output = nn.Linear(hidden, vocab_size)

    def forward(self, events):
        hidden, _ = self.lstm(self.embed(events))
        return self.output(hidden)


def make_batch(sequences):
    """Build padded inputs (START + events) and targets (events + END)."""
    cut = [list(s[:MAX_EVENTS]) for s in sequences]
    # A cut block did not really end, so it gets no END mark.
    ends = [[] if len(s) > MAX_EVENTS else [END] for s in sequences]
    width = max(len(s) for s in cut) + 1
    inputs = torch.full((len(cut), width), PAD)
    targets = torch.full((len(cut), width), PAD)
    for i, (events, end) in enumerate(zip(cut, ends)):
        inputs[i, :len(events) + 1] = torch.tensor([START] + events)
        goal = events + end
        targets[i, :len(goal)] = torch.tensor(goal)
    return inputs, targets


class LSTMDetector:
    """Learn normal event order. Score = the most surprising event in the block."""

    def __init__(self, vocab_size, seed=42):
        torch.manual_seed(seed)
        self.seed = seed
        self.net = NextEventLSTM(vocab_size)

    def _losses(self, sequences):
        inputs, targets = make_batch(sequences)
        logits = self.net(inputs)
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), targets,
                                           ignore_index=PAD, reduction="none")
        return loss, targets != PAD

    def fit(self, sequences, valid_sequences, epochs=10, batch_size=256, log=print):
        """Train on normal blocks. Keep the epoch with the lowest validation loss."""
        optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        rng = np.random.default_rng(self.seed)
        # Blocks of similar length go together, so there is little padding.
        order = np.argsort([len(s) for s in sequences], kind="stable")
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        best_loss, best_state = float("inf"), None
        for epoch in range(1, epochs + 1):
            self.net.train()
            for b in rng.permutation(len(batches)):
                loss, real = self._losses([sequences[i] for i in batches[b]])
                loss = loss.sum() / real.sum()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            valid_loss = self.mean_loss(valid_sequences)
            log(f"  epoch {epoch:2d}: validation loss {valid_loss:.4f}")
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def mean_loss(self, sequences, batch_size=512):
        self.net.eval()
        total = count = 0
        for i in range(0, len(sequences), batch_size):
            loss, real = self._losses(sequences[i:i + batch_size])
            total += loss.sum().item()
            count += real.sum().item()
        return total / count

    @torch.no_grad()
    def scores(self, sequences, batch_size=512):
        self.net.eval()
        order = np.argsort([len(s) for s in sequences], kind="stable")
        result = np.zeros(len(sequences))
        for i in range(0, len(order), batch_size):
            part = order[i:i + batch_size]
            chosen = [sequences[j] for j in part]
            loss, _ = self._losses(chosen)
            result[part] = loss.max(dim=1).values.numpy()
        return result
