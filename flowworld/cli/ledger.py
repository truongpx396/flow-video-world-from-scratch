"""`flowworld ledger`: measure each efficiency technique on this computer (chapter 08)."""

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

from flowworld.core.config import load_config
from flowworld.core.device import hardware
from flowworld.core.results import RESULTS, write_result

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / "chapters" / "ch08_faster"


def newest_run(folder: str | Path = "runs") -> Path | None:
    """The folder of the last ledger run that has finished."""
    finished = [path.parent for path in Path(folder).glob("ch08*/ledger.json")]
    finished = [path for path in finished if (path / "result.json").exists()]
    return max(finished, key=lambda path: (path / "result.json").stat().st_mtime, default=None)


def entries(run: Path, command: str, git_commit: str, computer: str) -> list[dict]:
    """Turn one run into ledger entries. A technique that did not run gives no entry."""
    facts = json.loads((run / "result.json").read_text(encoding="utf-8"))
    ledger = json.loads((run / "ledger.json").read_text(encoding="utf-8"))
    made = []
    for name, entry in ledger.items():
        if "problem" in entry:
            continue
        units = {"quality": "0-1", "seconds": "s", "megabytes": "MB"}
        metrics = {
            key: {"low": round(entry[key], 4), "high": round(entry[key], 4), "unit": unit}
            for key, unit in units.items()
        }
        made.append(
            {
                "id": f"ledger-{facts['device']}-{name}",
                "kind": "ledger",
                "owner": "ch08",
                "command": command,
                "settings_sha": facts["settings_sha"],
                "git_commit": git_commit,
                "seeds": [facts["seed"]],
                "hardware": f"{computer}, {facts['device']}",
                "torch": facts["torch"],
                "date": datetime.date.today().isoformat(),
                "metrics": metrics,
                "minutes": round(entry["minutes"], 1),
                "peak_memory_gb": facts["peak_memory_gb"],
                "cost_usd": 0,
                "technique": name.replace("-", " ").capitalize(),
                "chapter": "ch08",
                "baseline_id": f"ledger-{facts['device']}-baseline",
                "speed_ratio": round(entry["speed_ratio"], 3),
                "memory_ratio": round(entry["memory_ratio"], 3),
                "quality_change": round(entry["quality_change"], 3),
                "helped": entry["helped"],
            }
        )
    return made


def git(*command: str) -> str:
    """Ask git about the project."""
    return subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()


def main(argv: list[str] | None = None) -> int:
    """Run chapter 08, which prints the table. With `--save`, also write result files."""
    parser = argparse.ArgumentParser(
        prog="flowworld ledger",
        description="Measure each efficiency technique on this computer. The laptop settings "
        "need some hours. You can stop at any time and go on with --resume.",
    )
    parser.add_argument("--config", default="laptop", choices=["laptop", "smoke"])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--resume", action="store_true", help="continue the last run")
    parser.add_argument("--save", action="store_true", help="for authors: write to results/")
    args = parser.parse_args(argv)
    settings = CHAPTER / "configs" / f"{args.config}.toml"
    if args.save and args.config == "smoke":
        print("The smoke settings are too short to say anything, so they are never saved.")
        return 2
    if args.save and git("status", "--porcelain", "--", ".", ":!results"):
        print("Commit your changes first, so that the result can name the code that made it.")
        return 2
    words = [sys.executable, CHAPTER / "summary.py", "--config", settings]
    words += ["--device", args.device, *(["--resume"] if args.resume else [])]
    code = subprocess.run([str(word) for word in words], check=False).returncode
    if code or not args.save:
        return code
    run = newest_run()
    if run is None or load_config(settings).sha() not in (run / "result.json").read_text():
        print("The run has not finished yet, so nothing was saved. Continue with --resume")
        return 3
    command = "flowworld ledger --save"
    for entry in entries(run, command, git("rev-parse", "HEAD"), hardware()):
        print("wrote", write_result(entry, RESULTS).name)
    print("Now rebuild the page: tools/build_reference.py")
    return 0
