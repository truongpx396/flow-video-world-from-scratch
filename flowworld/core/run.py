"""One run: its folder, log, samples, checkpoints, time limit, and exit code."""

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path

import torch

from flowworld.core.checkpoint import load_training, save_training
from flowworld.core.config import Config, ConfigError, load_config
from flowworld.core.device import MemoryMeter, pick_device

OUT_OF_MEMORY_HELP = """Out of memory. Reduce these settings one at a time, in this order:
  1. train.batch   half as many clips at once
  2. world.frames  shorter clips
  3. world.size    smaller pictures
  4. model.width   a smaller model (it will also be weaker)"""


class CheckFailed(Exception):
    """A run finished, but a score or test did not reach its target."""


class Run:
    """A run folder: settings.json, log.jsonl, samples/, checkpoints/, and result.json."""

    def __init__(
        self,
        config: Config,
        name: str,
        root: str | Path = "runs",
        device: str | torch.device = "auto",
        resume: bool = False,
        data: str = "practice-world",
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config, self.data, self.clock = config, data, clock
        self.device = pick_device(device) if isinstance(device, str) else device
        self.hit_time_limit = False
        self._started, self._earlier = clock(), 0.0
        self._last_sample: float | None = None
        self._last_save = 0.0
        self.resume = resume
        self.folder = self._find(Path(root), name) if resume else self._create(Path(root), name)
        self.samples = self.folder / "samples"
        self.meter = MemoryMeter(self.device)
        self.meter.look()
        torch.manual_seed(config.run.seed)

    # ---- the folder ----

    @staticmethod
    def _existing(root: Path, name: str) -> list[int]:
        """Numbers of the runs called `name`, `name-2`, `name-3`, and so on."""
        found = [re.fullmatch(re.escape(name) + r"(?:-(\d+))?", p.name) for p in root.glob("*")]
        return sorted(int(m[1] or 1) for m in found if m)

    def _create(self, root: Path, name: str) -> Path:
        """Make a new folder. An earlier run with the same name is never overwritten."""
        number = max(self._existing(root, name), default=0) + 1
        folder = root / (name if number == 1 else f"{name}-{number}")
        for part in ("samples", "checkpoints"):
            (folder / part).mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        (folder / "log.jsonl").touch()
        return folder

    def _find(self, root: Path, name: str) -> Path:
        """Find the newest run with this name, and check that its settings are the same."""
        numbers = self._existing(root, name)
        if not numbers:
            raise ConfigError(f"nothing to resume: no run called `{name}` in {root}")
        folder = root / (name if numbers[-1] == 1 else f"{name}-{numbers[-1]}")
        saved, now = json.loads((folder / "settings.json").read_text()), asdict(self.config)
        # A longer limit or other log intervals do not change the training itself.
        for section, key in (("run", "max_hours"), *(("log", k) for k in now["log"])):
            saved[section][key] = now[section][key]
        for section, entries in now.items():
            for key, value in entries.items():
                if saved[section].get(key) != value:
                    raise ConfigError(
                        f"cannot resume {folder}: `{section}.{key}` was "
                        f"{saved[section].get(key)!r} and is now {value!r}"
                    )
        return folder

    # ---- while training ----

    @property
    def minutes(self) -> float:
        """Training time so far, including the time before a resume."""
        return (self._earlier + self.clock() - self._started) / 60

    def steps(self, model, optimizer, part: str = "") -> Iterator[int]:
        """Count the training steps. Save regularly, resume, and stop at the time limit.

        A run that trains several models, one after the other, gives each `part` its own name.
        """
        first, last = 0, self.folder / "checkpoints" / part / "last"
        if self.resume and not last.exists() and last.with_name("new").exists():
            os.replace(last.with_name("new"), last)  # it stopped between the two renames of a save
        if self.resume and last.exists():
            progress = load_training(last, model, optimizer)
            first, self._earlier = progress["next_step"], progress["seconds"]
            self._trim_log(first)
        self._last_save = self.minutes
        with self.meter:
            for step in range(first, self.config.train.steps):
                yield step
                self.hit_time_limit = self.minutes >= self.config.run.max_hours * 60
                end = self.hit_time_limit or step + 1 == self.config.train.steps
                if end or self.minutes - self._last_save >= self.config.log.save_every_minutes:
                    self._save(last, model, optimizer, step + 1)
                if self.hit_time_limit:
                    print(f"Time limit reached after step {step}. Everything is saved.")
                    return

    def _save(self, last: Path, model, optimizer, next_step: int) -> None:
        """Write the new checkpoint completely before the old one is replaced."""
        new, old = last.with_name("new"), last.with_name("old")
        for leftover in (new, old):
            shutil.rmtree(leftover, ignore_errors=True)
        progress = {"next_step": next_step, "seconds": self.minutes * 60}
        save_training(new, model, optimizer, progress, asdict(self.config), self.data)
        if last.exists():
            os.replace(last, old)
        os.replace(new, last)
        shutil.rmtree(old, ignore_errors=True)
        self._last_save = self.minutes

    def _trim_log(self, first: int) -> None:
        """Drop log lines written after the last save. Those steps will run again."""
        path = self.folder / "log.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("".join(f"{x}\n" for x in lines if json.loads(x).get("step", -1) < first))

    def log(self, step: int, **values: float) -> None:
        """Add one line to log.jsonl."""
        row = {"step": step, "minutes": round(self.minutes, 3), **values}
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    def sample_due(self) -> bool:
        """True at the start, and then every `log.sample_every_minutes`."""
        now, every = self.minutes, self.config.log.sample_every_minutes
        if self._last_sample is None or now - self._last_sample >= every:
            self._last_sample = now
            return True
        return False

    def finish(self, metrics: dict[str, float]) -> Path:
        """Write result.json: the scores of this one run, with everything needed to repeat it."""
        path = self.folder / "result.json"
        result = {
            "seed": self.config.run.seed,
            "settings_sha": self.config.sha(),
            "device": self.device.type,
            "torch": torch.__version__,
            "minutes": round(self.minutes, 2),
            "peak_memory_gb": round(self.meter.peak_gb, 2),
            "metrics": metrics,
        }
        path.write_text(json.dumps(result, indent=2) + "\n")
        return path


def parse_command(argv: list[str] | None = None) -> tuple[Config, torch.device, bool]:
    """Read `--config FILE [--device NAME] [--resume] [section.key=value ...]`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="settings file (TOML)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--resume", action="store_true", help="continue the last run")
    parser.add_argument("changes", nargs="*", metavar="section.key=value")
    args = parser.parse_args(argv)
    return load_config(args.config, args.changes), pick_device(args.device), args.resume


def guarded(main: Callable[[], object]) -> int:
    """Run `main` and turn problems into the exit codes of contracts/cli.md."""
    try:
        main()
    except ConfigError as error:
        print(f"Settings problem: {error}", file=sys.stderr)
        return 2
    except CheckFailed as error:
        print(f"Check failed: {error}", file=sys.stderr)
        return 3
    except Exception as error:
        if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
            print(OUT_OF_MEMORY_HELP, file=sys.stderr)
            return 4
        traceback.print_exc()
        return 1
    return 0
