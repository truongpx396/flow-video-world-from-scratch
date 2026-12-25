"""Measure a chapter: run it with several seeds, and save the ranges in `results/`.

    python tools/measure.py ch02 laptop             # writes results/ch02-laptop.json
    python tools/measure.py ch02 smoke --device cpu

The runs go one after another, so that they do not slow each other down. Commit your work first:
the result names the commit that made it.
"""

import argparse
import datetime
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flowworld.core.config import load_config  # noqa: E402
from flowworld.core.device import memory_in_use_gb, total_memory_gb  # noqa: E402
from flowworld.core.results import LAPTOP_LIMIT_GB, write_result  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def hardware() -> str:
    """The processor and the memory size, such as `Apple M4 Pro, 24 GB`."""
    name = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        name = subprocess.check_output(command, text=True).strip()
    return f"{name}, {total_memory_gb():.0f} GB"


def combine(runs: list[dict], **facts) -> dict:
    """One reference result from several runs. It shows the worst time and memory."""
    metrics = {}
    for name in runs[0]["metrics"]:
        values = [round(run["metrics"][name], 3) for run in runs]
        unit = "ms" if name.endswith("_ms") else "0-1"
        metrics[name] = {"low": min(values), "high": max(values), "unit": unit}
    return {
        **facts,
        "kind": "reference",
        "seeds": [run["seed"] for run in runs],
        "torch": runs[0]["torch"],
        "date": datetime.date.today().isoformat(),
        "metrics": metrics,
        "minutes": max(0.1, round(max(run["minutes"] for run in runs), 1)),
        "peak_memory_gb": round(max(run["peak_memory_gb"] for run in runs), 1),
        "cost_usd": 0,
    }


def git(*command: str) -> str:
    """Ask git about the project."""
    return subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()


def main(argv: list[str] | None = None) -> int:
    """Run all seeds, then write the result."""
    parser = argparse.ArgumentParser(description="Measure a chapter with several seeds.")
    parser.add_argument("chapter", help="such as ch02")
    parser.add_argument("config", help="name of a settings file, such as laptop")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    folders = list(ROOT.glob(f"chapters/{args.chapter}_*"))
    if len(folders) != 1:
        print(f"No chapter called {args.chapter}")
        return 2
    script = folders[0].relative_to(ROOT) / "summary.py"
    settings = folders[0].relative_to(ROOT) / "configs" / f"{args.config}.toml"
    if git("status", "--porcelain", "--", ".", ":!results"):  # earlier results may wait
        print("Commit your changes first, so that the result can name the code that made it.")
        return 2
    used = memory_in_use_gb()
    if args.config == "laptop" and used >= LAPTOP_LIMIT_GB:
        print(f"Other programs already use {used:.1f} GB. A laptop result must stay under")
        print(f"{LAPTOP_LIMIT_GB} GB for the whole computer. Close some programs and try again.")
        return 2

    command = f"python {script.as_posix()} --config {settings.as_posix()}"
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        for seed in args.seeds:
            print(f"--- seed {seed}", flush=True)
            words = [sys.executable, ROOT / script, "--config", ROOT / settings]
            words += ["--device", args.device, f"run.seed={seed}"]
            subprocess.run([str(word) for word in words], cwd=folder, check=True)
            newest = max(Path(folder).glob("runs/*/result.json"), key=lambda p: p.stat().st_mtime)
            runs.append(json.loads(newest.read_text(encoding="utf-8")))
    device = runs[0]["device"]
    result = combine(
        runs,
        id=f"{args.chapter}-{args.config}",
        owner=args.chapter,
        command=command,
        settings_sha=load_config(ROOT / settings).sha(),
        git_commit=git("rev-parse", "HEAD"),
        hardware=f"{hardware()}, {'processor only' if device == 'cpu' else device}",
    )
    try:
        print(f"wrote {write_result(result).relative_to(ROOT)}")
    except ValueError as error:
        print(f"Not saved. {error}")
        return 3
    print("Now rebuild the pages: tools/build_chapters.py and tools/build_reference.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
