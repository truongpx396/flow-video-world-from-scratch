"""The small run works on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import av
import pytest
import torch

from flowworld.play.worlds import open_world

FOLDER = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, FOLDER / "summary.py", "--config", FOLDER / "configs/smoke.toml"]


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
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert metrics.pop("exam_seconds") > 0  # never exactly the same
    return metrics


def test_smoke_run_makes_a_world_that_you_can_play_and_repeats(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch21"
    with av.open(str(folder / "samples" / "world_0.mp4")) as movie:
        assert len(movie.streams.video) == len(movie.streams.audio) == 1
    metrics = scores_of(folder)
    assert set(metrics) >= {"shape", "action", "sync_ms", "sync_ms_of_another_clip"}
    game = open_world(folder, torch.device("cpu"))()
    assert game.step(1).shape == (32, 32, 3) and game.heard.shape == (1600,)

    (tmp_path / "part").mkdir()
    stopped = run(tmp_path / "part", "run.max_hours=0")  # stops after the first step
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    again = scores_of(tmp_path / "part" / "runs" / "ch21")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits
