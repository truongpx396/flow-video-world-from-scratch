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


def scores_of(folder):
    """All scores of a run, without the speed, which is never the same twice."""
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert metrics.pop("frames_per_second") > 0
    return metrics


def test_smoke_run_makes_samples_and_scores_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch11"
    assert (folder / "samples" / "movie.gif").exists()
    metrics = scores_of(folder)
    names = {"shape", "steady", "motion", "speed_ratio", "shape_late", "motion_late"}
    assert set(metrics) >= names
    assert second.returncode == 0, second.stderr
    again = scores_of(tmp_path / "runs" / "ch11-2")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_a_stopped_run_continues(tmp_path):
    whole = run(tmp_path)
    assert whole.returncode == 0, whole.stderr
    (tmp_path / "part").mkdir()
    stopped = run(tmp_path / "part", "run.max_hours=0")  # stops after the first step
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    results = [scores_of(folder / "runs" / "ch11") for folder in (tmp_path, tmp_path / "part")]
    assert results[0] == pytest.approx(results[1], abs=1e-3)
