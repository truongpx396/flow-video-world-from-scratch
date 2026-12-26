"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from flowworld.flow.few_step import FastWorld
from flowworld.flow.rollout import World
from flowworld.play.worlds import open_world

FOLDER = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, FOLDER / "summary.py", "--config", FOLDER / "configs/smoke.toml"]

STOP = """
import sys
sys.path.insert(0, {folder!r})
import summary
from flowworld.core.run import Run

steps = Run.steps

def few_steps(run, *parts):
    for step in steps(run, *parts):
        if step == {step}:
            run.config.run.max_hours = 0  # as if the time was over
        yield step

Run.steps = few_steps
sys.exit(summary.main(sys.argv[1:]))
"""


def run(folder, *more):
    return subprocess.run(
        [*map(str, COMMAND), "--device", "cpu", *more],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )


def scores_of(folder):
    """All scores, without the times: they are different in every run."""
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    timed = ("minutes", "per_second")
    return {name: x for name, x in metrics.items() if not name.endswith(timed)}


def test_smoke_run_makes_worlds_to_play_in_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    folder = tmp_path / "runs" / "ch14"
    metrics = scores_of(folder)
    for name in ("slow", "hasty", "teacher", "own", "shortcut"):
        scores = ("shape", "motion", "action", "variety", "travel")
        assert set(metrics) >= {f"{name}_{score}" for score in scores}
        assert (folder / "samples" / f"{name}.gif").exists()
    files = {"slow.safetensors": World, "": FastWorld}  # a folder opens the fast one
    for file, kind in files.items():
        game = open_world(folder / file, torch.device("cpu"))()
        assert type(game.make()) is kind and game.step(1).shape == (32, 32, 3)
    assert second.returncode == 0, second.stderr
    again = scores_of(tmp_path / "runs" / "ch14-2")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_a_stopped_run_continues(tmp_path):
    """The run can stop while the slow world learns, or while a method learns."""
    whole = run(tmp_path)
    assert whole.returncode == 0, whole.stderr
    expected = pytest.approx(scores_of(tmp_path / "runs" / "ch14"), abs=1e-3)
    script, options = tmp_path / "stop.py", [*map(str, COMMAND[2:]), "--device", "cpu"]
    for step in (5, 38):
        folder = tmp_path / str(step)
        folder.mkdir()
        script.write_text(STOP.format(folder=str(FOLDER), step=step), encoding="utf-8")
        stopped = subprocess.run(
            [sys.executable, str(script), *options],
            cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=600,
        )  # fmt: skip
        assert "Time limit reached" in stopped.stdout, stopped.stderr
        resumed = run(folder, "--resume")
        assert resumed.returncode == 0, resumed.stderr
        assert scores_of(folder / "runs" / "ch14") == expected
