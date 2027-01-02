"""The small run works on a processor alone, within 10 minutes (FR-027), and can be resumed."""

import json
import subprocess
import sys
from pathlib import Path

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


def test_smoke_run_does_all_experiments_and_can_be_resumed(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("first:")[0]
    folder = tmp_path / "runs" / "ch19"
    done = json.loads((folder / "experiments.json").read_text())
    tunings = ["lora", "lora_mixed", "all_weights", "fair_pairs", "random_pairs"]
    assert list(done) == ["first", *tunings]
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert "lora_new_shape" in metrics and "fair_pairs_motion" in metrics

    (folder / "experiments.json").write_text(json.dumps({"first": done["first"]}))
    second = run(tmp_path, "--resume")
    assert second.returncode == 0, second.stderr
    again = json.loads((folder / "experiments.json").read_text())
    assert again["first"] == done["first"]  # finished experiments do not run again
    for name in done:
        assert again[name].keys() == done[name].keys()
