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
    assert "Expected time" in first.stdout.split("half")[0]
    folder = tmp_path / "runs" / "ch17"
    done = json.loads((folder / "experiments.json").read_text())
    assert len(done) == 8 and all(facts["error"] > 0 for facts in done.values())
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert metrics["predicted_error"] > 0 and "token-experts_largest_share" in metrics

    kept = {name: done[name] for name in ("quarter", "half", "baseline")}
    (folder / "experiments.json").write_text(json.dumps(kept))
    second = run(tmp_path, "--resume")
    assert second.returncode == 0, second.stderr
    again = json.loads((folder / "experiments.json").read_text())
    assert again["baseline"] == kept["baseline"]  # finished experiments do not run again
    for name in done:
        assert abs(again[name]["error"] - done[name]["error"]) < 1e-3
