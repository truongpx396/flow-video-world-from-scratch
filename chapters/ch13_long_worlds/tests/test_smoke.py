"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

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
    return json.loads((folder / "result.json").read_text())["metrics"]


def test_smoke_run_compares_three_methods_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch13"
    metrics = scores_of(folder)
    for name in ("true", "noisy", "own"):
        assert (folder / "samples" / f"{name}.gif").exists()
        ends = {f"{name}_{score}_at_the_end" for score in ("shape", "motion", "action")}
        assert set(metrics) >= {*ends, f"{name}_drift"}
    assert (folder / "samples" / "quality.png").exists()
    assert second.returncode == 0, second.stderr
    again = scores_of(tmp_path / "runs" / "ch13-2")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_a_stopped_run_continues(tmp_path):
    """The run can stop while the base learns, or while one of the methods learns."""
    whole = run(tmp_path)
    assert whole.returncode == 0, whole.stderr
    expected = pytest.approx(scores_of(tmp_path / "runs" / "ch13"), abs=1e-3)
    script, options = tmp_path / "stop.py", [*map(str, COMMAND[2:]), "--device", "cpu"]
    for step in (5, 50):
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
        assert scores_of(folder / "runs" / "ch13") == expected
