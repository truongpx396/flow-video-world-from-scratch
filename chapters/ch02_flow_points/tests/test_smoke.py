"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_smoke_run_makes_samples_and_scores_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step")[0]
    folder = tmp_path / "runs" / "ch02"
    assert (folder / "samples" / "movie.gif").exists()
    assert list((folder / "samples").glob("step_*.png"))
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert metrics["on_shape"] > 0.3  # noise has less than 0.3
    assert second.returncode == 0
    again = json.loads((tmp_path / "runs" / "ch02-2" / "result.json").read_text())["metrics"]
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_finished_run_can_be_resumed_and_wrong_settings_are_explained(tmp_path):
    whole = run(tmp_path, "train.steps=60")
    assert whole.returncode == 0, whole.stderr
    assert run(tmp_path, "--resume", "train.steps=60").returncode == 0
    wrong = run(tmp_path, "train.stpes=60")
    assert wrong.returncode == 2 and "train.steps" in wrong.stderr
