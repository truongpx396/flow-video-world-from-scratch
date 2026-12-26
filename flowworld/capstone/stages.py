"""The stages of the capstone, one after the other. A finished stage is not repeated.

Each stage writes down what it was made from. If that has changed, for example because there is a
new autoencoder, the stage is out of date and runs again, and so do all stages after it.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch

from flowworld.capstone.tiers import STAGES, Tier
from flowworld.core.config import ConfigError
from flowworld.core.device import MemoryMeter
from flowworld.core.run import Run


def digest(path: Path) -> str:
    """A short text that changes if any byte of the file changes."""
    facts = path.stat()
    return read_and_digest(path, facts.st_mtime_ns, facts.st_size)


@lru_cache(maxsize=256)
def read_and_digest(path: Path, _time: int, _size: int) -> str:
    """The clips can have many GB. So we read a file only once, as long as nobody writes to it."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()[:16]


@dataclass
class Work:
    """What a stage gets: the settings, the folder of the whole run, and the machine."""

    tier: Tier
    folder: Path
    device: torch.device
    go_on: bool = False  # this stage was interrupted, so continue it
    facts: dict = field(default_factory=dict)  # numbers for the report card


class Capstone:
    """A run folder with one part per stage, and `stages.json`, which knows what is finished."""

    def __init__(self, tier: Tier, jobs, root="runs", device="auto", resume=False):
        self.tier, self.jobs = tier, jobs
        run = Run(tier.config, f"capstone-{tier.name}", root=root, device=device, resume=resume)
        self.folder, self.device = run.folder, run.device
        settings = self.folder / "tier.json"
        if settings.exists() and settings.read_text(encoding="utf-8") != tier.as_text():
            raise ConfigError(f"cannot resume {self.folder}: the plan of the stages has changed")
        settings.write_text(tier.as_text(), encoding="utf-8")
        self.path = self.folder / "stages.json"
        self.records = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}

    def made_from(self, name: str) -> str:
        """A fingerprint of the settings, and of all files from the stages before this one.

        The last stage alone is not enough. A new autoencoder for sound changes nothing in `world`,
        which never hears anything. But `sound`, the stage after it, must run again.
        """
        before = [file for one in STAGES[: STAGES.index(name)] for file in self.jobs[one].files]
        everything = [self.tier.sha(), *(digest(self.folder / file) for file in before)]
        return hashlib.sha256("+".join(everything).encode()).hexdigest()[:16]

    def is_current(self, name: str) -> bool:
        """Is this stage finished, with the files that are here now?"""
        record = self.records.get(name)
        if not record or not record["finished"]:
            return False
        files = [self.folder / file for file in self.jobs[name].files]
        if not all(file.exists() for file in files):
            return False
        same = record["files"] == {file.name: digest(file) for file in files}
        return same and record["made_from"] == self.made_from(name)

    def run(self, say: Callable[[str], None] = print) -> dict:
        """Run all stages that are missing or out of date. Returns the records of all stages."""
        for name in STAGES:
            if self.is_current(name):
                say(f"{name}: finished earlier")
                continue
            record, source = self.records.get(name), self.made_from(name)
            go_on = bool(record) and not record["finished"] and record["made_from"] == source
            if record and not go_on:
                say(f"{name}: out of date, because something before it has changed")
            say(f"--- {name}: {self.jobs[name].about}")
            earlier = record["hours"] if go_on else 0.0
            self.write(name, {"finished": False, "made_from": source, "hours": earlier})
            work, start = Work(self.tier, self.folder, self.device, go_on), time.monotonic()
            with MemoryMeter(self.device) as meter:
                try:
                    self.jobs[name].do(work)
                except BaseException:  # also Ctrl+C: the time was used, so it counts
                    hours = earlier + (time.monotonic() - start) / 3600
                    self.write(name, {"finished": False, "made_from": source, "hours": hours})
                    raise
            files = [self.folder / file for file in self.jobs[name].files]
            facts = {
                "finished": True,
                "made_from": source,
                "hours": earlier + (time.monotonic() - start) / 3600,
                "peak_memory_gb": meter.peak_gb,
                "files": {file.name: digest(file) for file in files},
            }
            self.write(name, facts | {"facts": work.facts})
        return self.records

    def write(self, name: str, record: dict) -> None:
        """Remember one stage. The file is complete at every moment."""
        self.records[name] = record
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(self.records, indent=2) + "\n", encoding="utf-8")
        new.replace(self.path)


@dataclass
class Job:
    """What a stage does, and the files that it leaves for the next one."""

    about: str
    files: tuple[str, ...]
    do: Callable[[Work], None]
