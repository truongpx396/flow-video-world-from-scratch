"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

from flowworld.cli.ledger import entries
from flowworld.core.results import check_result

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


def test_smoke_run_writes_a_full_ledger_and_can_be_resumed(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("minutes, finished")[0]
    folder = tmp_path / "runs" / "ch08"
    ledger = json.loads((folder / "ledger.json").read_text())
    assert len(ledger) == 10 and "problem" in ledger["compilation"]
    for name, entry in ledger.items():
        if name != "compilation":
            assert entry["speed_ratio"] > 0 and entry["helped"] in ("yes", "no", "depends"), name
    assert ledger["baseline"]["speed_ratio"] == ledger["baseline"]["memory_ratio"] == 1
    assert ledger["gradient-checkpointing"]["memory_ratio"] < 0.5
    assert ledger["latents"]["memory_ratio"] < 0.5
    # the entries for the results folder follow the contract
    for entry in entries(folder, "flowworld ledger", "b" * 40, "a made-up laptop"):
        assert check_result(entry) == []

    del ledger["muon"], ledger["together"]
    (folder / "ledger.json").write_text(json.dumps(ledger))
    second = run(tmp_path, "--resume")
    assert second.returncode == 0, second.stderr
    again = json.loads((folder / "ledger.json").read_text())
    assert len(again) == 10 and again["baseline"] == ledger["baseline"]
