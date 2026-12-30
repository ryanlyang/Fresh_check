"""Read-only replay diagnosis for release 005c3d11c368f934. No Slurm calls."""

import ast
import hashlib
import json
import re

import pytest
import torch

from jetclass_embedding_distillation import quality
from scripts import jetclass_sporc_replay_probe as probe


def test_probe_payload(capsys):
    probe.print_job()
    script = capsys.readouterr().out
    outer, inner = re.findall(r"<<'(JC_PARITY_(?:JOB|PY)_[0-9a-f]{16})'", script)
    assert script.splitlines().count(outer) == script.splitlines().count(inner) == 1
    body = script.split(f"<<'{inner}'\n", 1)[1].split("\n" + inner + "\n", 1)[0] + "\n"
    ast.parse(body, feature_version=(3, 10))
    shell = script.replace(body, "")
    assert hashlib.sha256(body.encode("ascii")).hexdigest() in shell
    assert shell.count("sbatch ") == 1 and "#SBATCH --gres=gpu:a100:1" in shell
    assert "for mode in " + " ".join(probe.MODES) + "; do" in shell
    assert probe.ROOT + "/source" in shell and "--reviewed" not in shell


@pytest.fixture
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield torch.device("cpu")
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize("name", probe.STUDENTS)
def test_control_matches_unmodified_native_trajectory(name, cpu):
    baseline = probe.native_control(name, cpu, {})
    actual = quality.zero_cycle(name, cpu, {})
    assert baseline["lookahead_steps"] == actual["lookahead_steps"] == 6
    assert baseline["draws"] == actual["active"]
    assert baseline["native"] == actual["native"]


def test_injected_difference_keeps_first_failure(monkeypatch, cpu, capsys):
    make_fit = quality.make_fit

    def perturb(module, args, result):
        logits, embedding, predictions = result
        change = torch.zeros_like(logits)
        change[1, 6] = 5.364418029785156e-7
        return logits + change, embedding, predictions

    def changed(name, **options):
        fit = make_fit(name, **options)
        if name == "P1":
            fit.register_forward_hook(perturb)
        return fit

    monkeypatch.setattr(quality, "make_fit", changed)
    monkeypatch.setattr(quality, "slim_reference", lambda *a: None)
    monkeypatch.setattr(probe, "STUDENTS", ("P1",))
    assert not probe.exercise(cpu, "original", {})
    results = [json.loads(line.removeprefix("JC_PROBE ")) for line in
               capsys.readouterr().out.splitlines() if line.startswith("JC_PROBE ")]
    assert [r["run"] for r in results] == ["first", "repeat"]
    for row in results:
        assert row["left"] == "P0" and row["right"] == "P1"
        assert row["status"] == "FAIL" and row["check"] == "zero_cycle"
        assert row["attempt"] == 1 and 0 < row["logit_max_abs"] < 1e-6
        assert row["changed_predictions"] == 0
