"""Measure chapters with 3 seeds on a cloud machine with one or more graphics cards.

    python tools/measure_cloud.py --name t4 --out /kaggle/working/t4 --hours 8 ch02 ch03 trials
    python tools/measure_cloud.py --name t4 --out /kaggle/working/t1 --hours 11 t1-split t1-full

Each card takes one training after another. A training only starts when it will probably finish in
time. The next session gets the earlier output with `--earlier FOLDER`, and skips what is done.

The results are called `ch02-t4`, not `ch02-laptop`: the chapters promise numbers of a laptop.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from flowworld.core.config import load_config  # noqa: E402
from flowworld.core.device import hardware  # noqa: E402
from flowworld.core.results import write_result  # noqa: E402
from tools.cloud import environment  # noqa: E402
from tools.measure import combine, git  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Minutes of one seed on a Tesla T4, rounded up. Most come from docs/hardware_notes.md.
MINUTES = {
    **{"ch02": 4, "ch03": 15, "ch04": 40, "ch05": 380, "ch06": 8, "ch07": 150, "ch09": 180},
    **{"ch10": 500, "ch11": 150, "ch12": 160, "ch13": 130, "ch14": 120, "ch15": 45, "ch16": 480},
    **{"ch17": 60, "ch18": 4, "ch19": 170, "ch20": 115, "trials": 130},
}
ALL_CARDS = ("ch18",)  # measures how two cards share their work
NOT_KEPT = ("training.safetensors", "latents.safetensors")  # only needed to go on training
SHORT_TRIALS = "from tools import cloud; cloud.run('short trials', store={!r}, inputs='none')"
T1, T6 = "trials/t01_base_video/run.py --batch 16", "trials/t06_sound/run.py"
T10 = "trials/t10_pro/run.py --what"
LONG_TRIALS = {  # the commands of one card, one after another, each with its minutes of training
    "t1-split": {f"{T1} --attention split": 600},
    "t1-full": {f"{T1} --attention full": 600},
    "t6": {T6: 180, f"{T6} --causal": 180},
    "t10": {
        f"{T10} base": 180,
        f"{T10} object": 50,
        f"{T10} judge": 50,
        f"{T10} judge --random-pairs": 50,
        f"{T10} bits": 1,
    },
    "t10-experts": {f"{T10} experts": 180},
}
TRIALS = ("trials", *LONG_TRIALS)


@dataclass
class Job:
    """One training: a chapter with one seed, or the short trials."""

    chapter: str
    seed: int
    commands: list[list[str]]
    minutes: float

    @property
    def name(self) -> str:
        return f"{self.chapter}-seed{self.seed}"


def script(chapter: str) -> Path:
    """The program of a chapter."""
    return next(ROOT.glob(f"chapters/{chapter}_*")) / "summary.py"


def make_jobs(names: list[str], config: str, seeds: list[int], out: Path) -> list[Job]:
    """All trainings, in the order of `names`."""
    jobs = []
    for name in names:
        if name == "trials":
            jobs.append(Job(name, 0, [["-c", SHORT_TRIALS.format(str(out))]], MINUTES[name]))
            continue
        if name in LONG_TRIALS:
            parts = LONG_TRIALS[name].items()
            commands = [[*command.split(), "--minutes", str(minutes)] for command, minutes in parts]
            total = sum(minutes for _, minutes in parts)
            jobs.append(Job(name, 0, commands, total + 20))  # 20 for scores and saving
            continue
        settings = script(name).parent / "configs" / f"{config}.toml"
        words = [str(script(name)), "--config", str(settings)]
        jobs += [Job(name, s, [[*words, f"run.seed={s}"]], MINUTES.get(name, 60)) for s in seeds]
    return jobs


def keep(run: Path, out: Path) -> None:
    """Copy the result, log, samples, and model of a run, but no data and no optimizer."""
    for path in sorted(run.rglob("*")):
        inside = path.relative_to(run)
        unwanted = "messy" in inside.parts or path.name in NOT_KEPT
        if path.is_file() and not unwanted:
            (out / inside).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out / inside)


def train(job: Job, card: str, out: Path, work: Path, end: float) -> None:
    """Run one training on one card, and keep what it made."""
    folder, log = work / job.name, out / "logs" / f"{job.name}.txt"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{clock()} start {job.name} on card {card}", flush=True)
    began = time.monotonic()
    place = {"CUDA_VISIBLE_DEVICES": card} if card != "all" else {}
    trial_runs = {"TRIAL_RUNS": str(out / "trials")} if job.chapter in LONG_TRIALS else {}
    with open(log, "w", encoding="utf-8") as file:
        for command in job.commands:
            process = subprocess.Popen(
                [sys.executable, *command],
                cwd=ROOT if job.chapter in TRIALS else folder,
                env=environment(**place, **trial_runs),
                stdout=file,
                stderr=subprocess.STDOUT,
            )
            try:
                code = process.wait(max(1, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.terminate()
                code = f"no time left, {process.wait()}"
            if code != 0:
                break  # the next command may need the result of this one
    if job.chapter in TRIALS:  # a trial has no result file, so show its scores here
        print(log.read_text(encoding="utf-8"), flush=True)
    for result in folder.glob("runs/*/result.json"):
        if "Time limit reached" in log.read_text(encoding="utf-8"):
            code = "stopped by its own time limit, so its result does not count"
        else:
            keep(result.parent, out / "runs" / job.name)
    minutes = (time.monotonic() - began) / 60
    print(f"{clock()} end {job.name}: {minutes:.1f} minutes, exit code {code}", flush=True)
    shutil.rmtree(folder, ignore_errors=True)


def clock() -> str:
    """The time, for the log."""
    return datetime.datetime.now().strftime("%H:%M")


def work_through(jobs: list[Job], cards: list[str], do, end: float) -> list[Job]:
    """Share the jobs between the cards. Returns the jobs that did not fit into the time."""
    lock, waiting = threading.Lock(), list(jobs)

    def take() -> Job | None:
        with lock:
            left = (end - time.monotonic()) / 60
            job = next((job for job in waiting if job.minutes <= left), None)
            if job:
                waiting.remove(job)
            return job

    def lane(card: str) -> None:
        while job := take():
            do(job, card)

    lanes = [threading.Thread(target=lane, args=(card,)) for card in cards]
    for one in lanes:
        one.start()
    for one in lanes:
        one.join()
    return waiting


def collect(names: list[str], config: str, seeds: list[int], out: Path, label: str) -> list[str]:
    """Write one result for each chapter that has all seeds. Returns the chapters without one."""
    missing = []
    for name in names:
        files = [out / "runs" / f"{name}-seed{seed}" / "result.json" for seed in seeds]
        if name in TRIALS:
            continue
        if not all(file.exists() for file in files):
            missing.append(name)
            continue
        settings = script(name).parent / "configs" / f"{config}.toml"
        places = [path.relative_to(ROOT).as_posix() for path in (script(name), settings)]
        count = torch.cuda.device_count()
        card = torch.cuda.get_device_name() if count else "no graphics card"
        used = f"{count} cards at once" if name in ALL_CARDS else "other runs on the other cards"
        result = combine(
            [json.loads(file.read_text(encoding="utf-8")) for file in files],
            id=f"{name}-{label}",
            owner=name,
            command=f"python {places[0]} --config {places[1]}",
            settings_sha=load_config(settings).sha(),
            git_commit=git("rev-parse", "HEAD"),
            hardware=f"{hardware()}, {card}{f', {used}' if count > 1 else ''}",
        )
        write_result(result, out / "results")
        print("RESULT " + json.dumps(result), flush=True)
    return missing


def main(argv: list[str] | None = None) -> int:
    """Train, collect, and say what is still missing."""
    parser = argparse.ArgumentParser(description="Measure chapters on a cloud machine.")
    parser.add_argument("names", nargs="+", metavar="NAME", help="ch02, trials, t1-split, ...")
    parser.add_argument("--name", required=True, help="short name of the card, such as t4")
    parser.add_argument("--out", type=Path, required=True, help="folder that is kept")
    parser.add_argument("--work", type=Path, default=Path("/tmp/measure"), help="other files")
    parser.add_argument("--earlier", type=Path, help="output of an earlier session")
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--config", default="laptop")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args(argv)

    end = time.monotonic() + 3600 * args.hours
    for folder in args.earlier.rglob("runs") if args.earlier else ():
        shutil.copytree(folder, args.out / "runs", dirs_exist_ok=True)
    jobs = make_jobs(args.names, args.config, args.seeds, args.out)
    jobs = [job for job in jobs if not (args.out / "runs" / job.name / "result.json").exists()]
    shared = [job for job in jobs if job.chapter in ALL_CARDS]
    cards = [str(number) for number in range(torch.cuda.device_count())] or ["all"]

    def do(job: Job, card: str) -> None:
        train(job, card, args.out, args.work, end)

    late = work_through(shared, ["all"], do, end)
    late += work_through([job for job in jobs if job not in shared], cards, do, end)
    missing = collect(args.names, args.config, args.seeds, args.out, args.name)
    print("Not started, because the time was too short:", [job.name for job in late] or "none")
    print("Chapters without a complete result:", missing or "none")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "agg")
    raise SystemExit(main())
