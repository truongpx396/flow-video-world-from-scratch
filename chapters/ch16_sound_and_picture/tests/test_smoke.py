"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import av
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
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    for name in ("two_seconds_per_clip", "one_seconds_per_clip"):  # never exactly the same
        assert metrics.pop(name) > 0
    return metrics


def test_smoke_run_makes_movies_and_scores_and_repeats(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch16"
    for name in ("two_0.mp4", "one_5.mp4"):
        with av.open(str(folder / "samples" / name)) as movie:
            assert len(movie.streams.video) == len(movie.streams.audio) == 1
    metrics = scores_of(folder)
    names = {"sync_ms", "sync_ms_of_another_clip", "impacts_seen", "shape", "million_weights"}
    assert set(metrics) >= {f"{design}_{name}" for design in ("two", "one") for name in names}

    (tmp_path / "part").mkdir()
    stopped = run(tmp_path / "part", "run.max_hours=0")  # stops after the first step
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    again = scores_of(tmp_path / "part" / "runs" / "ch16")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_a_missing_model_of_chapter_10_is_explained(tmp_path):
    result = run(tmp_path, "train.start_from=runs/ch10")
    assert result.returncode != 0
    assert "Train chapter 10 first" in result.stderr and "Traceback" not in result.stderr
