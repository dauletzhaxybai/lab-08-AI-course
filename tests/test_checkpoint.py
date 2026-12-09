"""Checkpoint round trip, and every way a checkpoint file can be wrong."""

import json
import math

import numpy as np
import pytest

from shoplearn.checkpoint import CheckpointError, load, save, to_dict
from shoplearn.training import Settings, new_state, q_sha256, train


@pytest.fixture
def trained():
    return train(new_state(Settings(fee=200, seed=5, half_life=float("inf"))), 230)


def test_round_trip_is_exact(tmp_path, trained):
    path = tmp_path / "ck.json"
    save(trained, path)
    back = load(path)
    assert q_sha256(back.q) == q_sha256(trained.q)
    assert np.array_equal(back.visits, trained.visits)
    assert back.settings == trained.settings and math.isinf(back.settings.half_life)
    assert back.days_trained == 230


def test_resume_through_file_equals_one_run(tmp_path):
    settings = Settings(fee=200, seed=1)
    path = tmp_path / "ck.json"
    save(train(new_state(settings), 120), path)
    save(train(load(path), 80), path)  # out == resume
    assert np.array_equal(load(path).q, train(new_state(settings), 200).q)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        load(tmp_path / "nope.json")


@pytest.mark.parametrize("cut", [0, 1, 100, -2])
def test_truncated_file(tmp_path, trained, cut):
    path = tmp_path / "ck.json"
    save(trained, path)
    text = path.read_text()
    path.write_text(text[:cut] if cut >= 0 else text[:len(text) + cut])
    with pytest.raises(CheckpointError):
        load(path)


def test_not_json(tmp_path):
    path = tmp_path / "ck.json"
    path.write_bytes(b"\x00\xff garbage")
    with pytest.raises(CheckpointError):
        load(path)


def corrupt(tmp_path, trained, change):
    data = to_dict(trained)
    change(data)
    path = tmp_path / "ck.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(version=2), "version 2 is not supported"),
    (lambda d: d.update(version="1"), "not supported"),
    (lambda d: d.update(format="other"), "not a shoplearn checkpoint"),
    (lambda d: d.pop("q"), "missing field"),
    (lambda d: d["q"][3].__setitem__(2, d["q"][3][2] + 1.0), "checksum"),
    (lambda d: d["q"][3].__setitem__(2, None), "must be a number"),
    (lambda d: d["q"][10].__setitem__(5, 0.0), "must be null"),
    (lambda d: d["q"].pop(), "table"),
    (lambda d: d.update(days_trained=231), "add up"),
    (lambda d: d.update(days_trained=True), "integer"),
    (lambda d: d["visits"][0].__setitem__(0, -1), "integer"),
    (lambda d: d["settings"].update(alpha=2.0), "alpha"),
    (lambda d: d["settings"].update(fee="200"), "integer"),
    (lambda d: d["env"].update(day=99), "day"),
    (lambda d: d["env"].update(stock=42), "shop state"),
    (lambda d: d["env"].update(rng={"bit_generator": "PCG64"}), "shop state"),
    (lambda d: d.update(agent_rng={"bit_generator": "MT19937"}), "exploration"),
    (lambda d: d.update(agent_rng=None), "exploration"),
    (lambda d: d.clear(), "not a shoplearn checkpoint"),
])
def test_damaged_content(tmp_path, trained, change, message):
    with pytest.raises(CheckpointError, match=message):
        load(corrupt(tmp_path, trained, change))


def test_top_level_not_an_object(tmp_path):
    path = tmp_path / "ck.json"
    path.write_text("[1, 2, 3]")
    with pytest.raises(CheckpointError):
        load(path)


def test_failed_save_leaves_old_file(tmp_path, trained, monkeypatch):
    path = tmp_path / "ck.json"
    save(trained, path)
    before = path.read_bytes()

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr("shoplearn.checkpoint.os.replace", boom)
    with pytest.raises(OSError):
        save(train(trained, 1), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
