"""A trial that was paused ends exactly like one that was never paused."""

import argparse
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).resolve().parents[2] / "trials" / "shared.py"
SPEC = importlib.util.spec_from_file_location("trials_shared", PATH)
shared = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shared)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "RUNS", tmp_path)
    monkeypatch.setattr(shared, "battery_low", lambda: False)
    return tmp_path


def run(name="demo", resume=False, session=math.inf, minutes=10, bar=2.0, seed=0):
    """Train a tiny model. Every look at the clock takes a quarter of a minute."""
    torch.manual_seed(seed)
    model, critic = torch.nn.Linear(2, 1), torch.nn.Linear(1, 1)
    helper = torch.optim.AdamW(critic.parameters(), lr=0.1)
    ticks = iter(range(10_000))

    def loss(model, average, step):
        made = model(torch.randn(8, 2))
        helper.zero_grad()  # as in T5: the loss below also leaves gradients in the critic
        ((critic(made.detach()) - 1) ** 2).mean().backward()
        helper.step()
        return ((critic(made) - 3) ** 2).mean()

    def evaluate(average):
        torch.manual_seed(1)  # like the real trials
        return {"size": average.weight.abs().sum().item()}

    args = argparse.Namespace(minutes=minutes, resume=resume, session_minutes=session, seed=seed)
    average, scores, spent = shared.train(
        model,
        loss,
        args,
        evaluate,
        3,
        lambda s: s["size"] > bar,
        name=name,
        also=[critic, helper],
        clock=lambda: 15.0 * next(ticks),
    )
    return average.weight.clone(), scores, spent


def test_pausing_twice_changes_nothing(folder):
    whole = run("whole", bar=99)
    run("parts", bar=99, session=3)
    run("parts", bar=99, session=3, resume=True)
    parts = run("parts", bar=99, resume=True)
    # A pause adds a score, but it must not change the training.
    assert torch.equal(whole[0], parts[0])
    assert whole[1:] == parts[1:]
    assert json.loads((folder / "parts" / "summary.json").read_text())["finished"]


def test_a_finished_run_is_not_trained_again(capsys):
    first = run()
    again = run(resume=True)
    assert "already finished" in capsys.readouterr().out
    assert torch.equal(first[0], again[0]) and first[1:] == again[1:]


def test_a_paused_run_says_so_and_is_not_finished(folder, capsys):
    run(session=1)
    assert "PAUSED" in capsys.readouterr().out
    assert not json.loads((folder / "demo" / "summary.json").read_text())["finished"]


def test_other_settings_cannot_continue_a_run():
    run(session=1)
    with pytest.raises(SystemExit, match="Cannot continue"):
        run(resume=True, minutes=20)


def test_starting_again_keeps_the_earlier_run(folder):
    run(session=1)
    before = (folder / "demo" / "log.jsonl").read_text()
    run()
    assert (folder / "demo-old-1" / "log.jsonl").read_text() == before


def test_scoring_does_not_change_the_random_numbers_of_training():
    torch.manual_seed(5)
    state = shared.get_random(torch.device("cpu"))
    expected = torch.randn(3)
    shared.set_random(state, torch.device("cpu"))
    assert torch.equal(torch.randn(3), expected)
