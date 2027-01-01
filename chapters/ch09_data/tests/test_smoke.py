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


def test_smoke_run_cleans_trains_twice_and_repeats_after_a_stop(tmp_path):
    first, stopped = run(tmp_path), run(tmp_path, "run.max_hours=0")
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("clean clips")[0]
    folder = tmp_path / "runs" / "ch09"
    report = json.loads((folder / "report.json").read_text())
    assert {"file", "first", "last", "kept", "reason"} == set(report[0])
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    for name in ("clean", "messy"):
        assert (folder / "samples" / f"{name}.gif").exists()
        assert set(metrics) >= {f"{name}_shape", f"{name}_motion", f"{name}_share_with_jump"}
    assert metrics["share_with_caption"] > 0.95
    assert "Continue with --resume" in stopped.stdout
    assert not (tmp_path / "runs" / "ch09-2" / "result.json").exists()
    rest = run(tmp_path, "--resume")
    assert rest.returncode == 0, rest.stderr
    again = json.loads((tmp_path / "runs" / "ch09-2" / "result.json").read_text())["metrics"]
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits
