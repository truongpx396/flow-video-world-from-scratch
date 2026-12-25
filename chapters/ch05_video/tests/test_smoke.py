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
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch05"
    assert (folder / "samples" / "movie.gif").exists()
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert set(metrics) >= {"shape", "steady", "motion", "speed_ratio", "motion_without_guidance"}
    assert metrics["full_attention_time"] > 0
    assert second.returncode == 0
    again = json.loads((tmp_path / "runs" / "ch05-2" / "result.json").read_text())["metrics"]
    for name in ("full_attention_time",):  # a time, so it is never exactly the same
        assert metrics.pop(name) > 0 and again.pop(name) > 0
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits
