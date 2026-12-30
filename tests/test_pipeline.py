"""Tests with small made-up logs, so they need no download."""
import json

import joblib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src import evaluate
from src.models import ForestDetector, LSTMDetector, make_batch
from src.parsing import END, START, UNKNOWN, EventParser, group_by_block, mask, split_line
from src.prepare_hdfs import in_sample
from src.train import split_by_time


def normal_block(number):
    head = "081109 203518 143 INFO"
    block = f"blk_{number}"
    return ([f"{head} dfs.DataNode$DataXceiver: Receiving block {block} src: /10.0.0.1:5 dest: /10.0.0.2:6"] * 3
            + [f"{head} dfs.DataNode$PacketResponder: PacketResponder 1 for block {block} terminating"] * 3)


def broken_block(number):
    return [normal_block(number)[0],
            f"081109 203519 9 WARN dfs.DataNode: Disk is on fire while writing blk_{number}"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    lines = [line for n in range(200) for line in normal_block(n)]
    blocks = list(group_by_block(lines).values())
    parser = EventParser(folder / "drain_state.bin", fresh=True)
    parser.fit(text for block in blocks for _, text, _ in block)
    events = [parser.encode(block) for block in blocks]
    lstm = LSTMDetector(parser.vocab_size).fit(events, events, epochs=15, batch_size=16,
                                               log=lambda _: None)
    forest = ForestDetector(parser.vocab_size).fit(events)
    torch.save(lstm.net.state_dict(), folder / "lstm.pt")
    joblib.dump(forest.forest, folder / "isolation_forest.joblib")
    (folder / "metadata.json").write_text(json.dumps({
        "best_model": "lstm", "vocab_size": parser.vocab_size,
        "thresholds": {"lstm": 2.0, "isolation_forest": 0.6, "keyword_baseline": 1.0}}))
    return folder


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    from src.service import app
    with TestClient(app) as test_client:
        yield test_client


def test_mask_hides_changing_details():
    text = mask("Receiving block blk_-12 src: /10.0.0.1:50 size 99 file /user/root/part-01")
    assert text == "Receiving block <BLOCK> src: <IP> size <NUM> file <PATH>"


def test_split_line_finds_time_and_alerts():
    stamp, text, alert = split_line("081109 203518 143 WARN dfs.DataNode: slow blk_1")
    assert (stamp, text, alert) == ("081109203518", "dfs.DataNode slow <BLOCK>", True)


def test_new_templates_are_unknown(model_dir):
    parser = EventParser(model_dir / "drain_state.bin")
    records = group_by_block(broken_block(1))["blk_1"]
    assert parser.encode(records)[-1] == UNKNOWN


def test_split_by_time_never_mixes_old_and_new():
    blocks = {f"blk_{n}": [(f"{n:012d}", "text", False)] for n in range(100)}
    split = split_by_time(blocks)
    last_train = max(blocks[b][0][0] for b in split["train"])
    first_validation = min(blocks[b][0][0] for b in split["validation"])
    last_validation = max(blocks[b][0][0] for b in split["validation"])
    first_test = min(blocks[b][0][0] for b in split["test"])
    assert last_train < first_validation <= last_validation < first_test
    assert sum(map(len, split.values())) == 100


def test_sampling_is_repeatable_and_about_ten_percent():
    picked = [in_sample(f"blk_{n}") for n in range(20_000)]
    assert picked == [in_sample(f"blk_{n}") for n in range(20_000)]
    assert 0.08 < np.mean(picked) < 0.12


def test_batch_has_start_and_end():
    inputs, targets = make_batch([[4, 5]])
    assert inputs.tolist() == [[START, 4, 5]]
    assert targets.tolist() == [[4, 5, END]]


def test_threshold_and_metrics():
    truth, scores = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold = evaluate.best_threshold(truth, scores)
    assert 0.3 < threshold < 0.8
    result = evaluate.measure(truth, scores, threshold)
    assert (result["f1"], result["fp"], result["fn"]) == (1.0, 0, 0)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model": "lstm"}


def test_predict_tells_normal_from_abnormal(client):
    reply = client.post("/predict", json={"lines": normal_block(900) + broken_block(901)})
    assert reply.status_code == 200
    labels = {r["block_id"]: r["label"] for r in reply.json()["results"]}
    assert labels == {"blk_900": "normal", "blk_901": "abnormal"}


@pytest.mark.parametrize("body", [{"lines": []}, {"lines": ["no id here"]}, {}])
def test_bad_requests_are_refused(client, body):
    assert client.post("/predict", json=body).status_code == 422
