"""The command line against the contract in README: outputs, exit codes, error messages."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shoplearn.cli import main

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    """Run ``python -m shoplearn`` in a fresh process, as a user would."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def train(tmp_path, name, *extra):
    out = tmp_path / name
    assert main(["train", "--fee", "200", "--seed", "4", "--out", str(out), *extra]) == 0
    return out


def evaluate(path, capsys):
    capsys.readouterr()
    assert main(["evaluate", str(path)]) == 0
    return json.loads(capsys.readouterr().out)


def test_train_then_evaluate_in_fresh_processes(tmp_path):
    out = tmp_path / "ck.json"
    done = run("train", "--fee", 200, "--days", 500, "--seed", 0, "--out", out)
    assert done.returncode == 0, done.stderr
    shown = run("evaluate", out)
    assert shown.returncode == 0, shown.stderr
    report = json.loads(shown.stdout)  # exactly one JSON object
    for key in ["days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"]:
        assert key in report
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 0
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6


def test_resume_gives_same_table_as_one_run(tmp_path, capsys):
    one = train(tmp_path, "one.json", "--days", "700")
    part = train(tmp_path, "part.json", "--days", "250")
    train(tmp_path, "part.json", "--days", "450", "--resume", str(part))
    a, b = evaluate(one, capsys), evaluate(part, capsys)
    assert a["q_sha256"] == b["q_sha256"] and a["policy"] == b["policy"]
    assert b["days_trained"] == 700


def test_resume_keeps_saved_settings(tmp_path, capsys):
    opts = ["--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1"]
    one = train(tmp_path, "one.json", "--days", "300", *opts)
    part = train(tmp_path, "part.json", "--days", "100", *opts)
    train(tmp_path, "part2.json", "--days", "200", "--resume", str(part))  # saved values apply
    assert evaluate(one, capsys)["q_sha256"] == evaluate(tmp_path / "part2.json",
                                                         capsys)["q_sha256"]


def test_same_command_same_table(tmp_path, capsys):
    a = train(tmp_path, "a.json", "--days", "300")
    b = train(tmp_path, "b.json", "--days", "300")
    assert evaluate(a, capsys)["q_sha256"] == evaluate(b, capsys)["q_sha256"]


def test_compare_prints_one_json_object():
    done = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["fee"] == 200 and report["days"] == 300 and report["n_seeds"] == 2
    routes = {r["route"]: r for r in report["routes"]}
    assert set(routes) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["Q-learning"]["runs"] == 2
    for r in routes.values():
        assert {"regret_mean", "score_sd"} <= set(r)


BAD_ARGS = [
    ["train", "--days", "10", "--seed", "0", "--out", "X"],              # --fee missing
    ["train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "X"],
    ["train", "--fee", "1.5", "--days", "10", "--seed", "0", "--out", "X"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "X"],
    ["train", "--fee", "0", "--days", "10", "--seed", "-3", "--out", "X"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0"],              # --out missing
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--alpha", "1.1"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--half-life", "0"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--half-life", "nan"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--epsilon", "-0.1"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "X", "--epsilon", "abc"],
    ["evaluate"],
    ["compare", "--fee", "0", "--days", "10", "--n-seeds", "1"],
    ["compare", "--fee", "0", "--days", "10"],
    ["fly"],
    [],
]


@pytest.mark.parametrize("args", BAD_ARGS)
def test_bad_arguments_exit_2_without_writing(tmp_path, capsys, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "X").exists()


def test_bad_argument_in_fresh_process_has_no_traceback(tmp_path):
    done = run("train", "--fee", 0, "--days", -5, "--seed", 0, "--out", tmp_path / "X")
    assert done.returncode != 0 and "Traceback" not in done.stderr
    assert "--days" in done.stderr and not (tmp_path / "X").exists()


def error_of(capsys, args):
    capsys.readouterr()
    assert main(args) == 1
    err = capsys.readouterr().err
    assert err.startswith("shoplearn: error:") and err.count("\n") == 1
    return err


@pytest.mark.parametrize("flag, value", [("--fee", "100"), ("--seed", "5"), ("--alpha", "0.4"),
                                         ("--half-life", "inf"), ("--epsilon", "0.3")])
def test_resume_mismatch_is_refused(tmp_path, capsys, flag, value):
    ck = train(tmp_path, "ck.json", "--days", "50")
    before = ck.read_bytes()
    args = {"--fee": "200", "--seed": "4", flag: value}
    cmd = ["train", "--days", "10", "--resume", str(ck), "--out", str(tmp_path / "new.json")]
    for k, v in args.items():
        cmd += [k, v]
    err = error_of(capsys, cmd)
    assert flag in err and "does not match" in err
    assert not (tmp_path / "new.json").exists() and ck.read_bytes() == before


def test_resume_with_matching_optional_settings(tmp_path):
    ck = train(tmp_path, "ck.json", "--days", "50")
    assert main(["train", "--fee", "200", "--seed", "4", "--days", "5", "--alpha", "0.5",
                 "--half-life", "50", "--epsilon", "0.2", "--resume", str(ck),
                 "--out", str(ck)]) == 0


def test_missing_checkpoint(tmp_path, capsys):
    err = error_of(capsys, ["evaluate", str(tmp_path / "nope.json")])
    assert "does not exist" in err
    out = tmp_path / "out.json"
    error_of(capsys, ["train", "--fee", "200", "--seed", "4", "--days", "5",
                      "--resume", str(tmp_path / "nope.json"), "--out", str(out)])
    assert not out.exists()


def test_truncated_checkpoint_in_fresh_process(tmp_path):
    ck = train(tmp_path, "ck.json", "--days", "50")
    ck.write_bytes(ck.read_bytes()[:-40])
    out = tmp_path / "out.json"
    for cmd in (["evaluate", ck],
                ["train", "--fee", 200, "--seed", 4, "--days", 5, "--resume", ck, "--out", out]):
        done = run(*cmd)
        assert done.returncode == 1 and "Traceback" not in done.stderr
        assert "damaged" in done.stderr
    assert not out.exists()


def test_unknown_version(tmp_path, capsys):
    ck = train(tmp_path, "ck.json", "--days", "50")
    data = json.loads(ck.read_text())
    data["version"] = 99
    ck.write_text(json.dumps(data))
    assert "version 99" in error_of(capsys, ["evaluate", str(ck)])


def test_unwritable_out(tmp_path, capsys):
    err = error_of(capsys, ["train", "--fee", "0", "--seed", "0", "--days", "5",
                            "--out", str(tmp_path / "no" / "such" / "dir.json")])
    assert "cannot write" in err
