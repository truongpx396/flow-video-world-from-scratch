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
    folder = tmp_path / "runs" / "ch03"
    assert (folder / "samples" / "movie.gif").exists()
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert set(metrics) >= {
        "right_color",
        "right_shape",
        "right_object",
        "right_object_guidance_10",
    }
    assert all(0 <= value <= 1 for value in metrics.values())
    assert second.returncode == 0
    again = json.loads((tmp_path / "runs" / "ch03-2" / "result.json").read_text())["metrics"]
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits
