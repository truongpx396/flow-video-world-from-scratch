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


def scores(folder, name):
    return json.loads((folder / "runs" / name / "result.json").read_text())["metrics"]


def test_smoke_run_makes_clips_and_scores_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("Watch the result")[0]
    assert (tmp_path / "runs/ch00/samples/movie.gif").exists()
    found = scores(tmp_path, "ch00")
    assert set(found) == {"shape", "steady", "motion", "speed_ratio"}
    assert found["shape"] > 0.8
    assert second.returncode == 0
    assert scores(tmp_path, "ch00-2") == pytest.approx(found, abs=1e-3)


def test_one_step_is_not_enough(tmp_path):
    assert run(tmp_path, "flow.steps=1").returncode == 0
    assert scores(tmp_path, "ch00")["shape"] < 0.2
