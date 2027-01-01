"""Run a job on a free cloud notebook and keep its results when the session ends.

`notebooks/cloud_start.ipynb` uses this file. It runs in the notebook's own Python, so it needs
only the standard library. The job itself runs in the course's locked environment.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION_MINUTES = 480  # pause before the service stops the session
COPY_EVERY = 20  # minutes between copies to the storage
# What `pack` takes: everything but the large models.
SMALL = set(".json .jsonl .txt .npy .npz .gif .png .mp4 .wav".split())
CHECK_GPU = (
    "import numpy, PIL, flowworld.world, torch; x = torch.ones(64, 64, device='cuda'); "
    "assert (x @ x)[0, 0].item() == 64; print(torch.__version__, torch.cuda.get_device_name())"
)
CHECK_ANY = (  # enough for the quick run of a chapter
    "import numpy, PIL, flowworld.world, torch; "
    "card = torch.cuda.is_available() and torch.cuda.get_device_name(); "
    "print(torch.__version__, card or 'no graphics card, so this runs on the processor')"
)

T1, T4 = "trials/t01_base_video/run.py", "trials/t04_actions/run.py"
T5, T6 = "trials/t05_few_steps/run.py", "trials/t06_sound/run.py"
CHAPTERS = {f"chapter {path.name[2:4]}": path for path in sorted(ROOT.glob("chapters/ch[0-9]*"))}
# Each job is a list of commands. Trials get --resume and the time that is left in the session.
JOBS = {
    "quick check": [
        f"{T1} --minutes 0.3 --batch 8",
        f"{T4} --minutes 0.6 --session-minutes 0.2",  # pauses, and the next line continues it
        f"{T4} --minutes 0.6",
        f"{T6} --minutes 0.3",
        f"{T5} --method self-rollout --minutes 0.3",
        f"{T5} --method dmd --minutes 0.3",
    ],
    "short trials": [
        f"{T4} --minutes 30",
        f"{T6} --minutes 30",
        f"{T6} --causal --minutes 30",
        f"{T5} --method self-rollout --minutes 30",
    ],
    "T1 split": [f"{T1} --attention split --minutes 600 --batch 16"],
    "T1 full": [f"{T1} --attention full --minutes 600 --batch 16"],
    "T5 after T1": [f"{T5} --method dmd --minutes 30", f"{T5} --method shortcut --minutes 30"],
    "course tests": ["-m pytest -q -m 'not network'"],
    **{
        name: [f"chapters/{path.name}/summary.py --config chapters/{path.name}/configs/smoke.toml"]
        for name, path in CHAPTERS.items()
    },
}


def service():
    """Where this runs: colab, kaggle, or local."""
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    return "colab" if "COLAB_RELEASE_TAG" in os.environ else "local"


def storage(where=None):
    """The folder that outlives the session."""
    folders = {
        "colab": Path("/content/drive/MyDrive/flow-video-world"),
        "kaggle": Path("/kaggle/working/flow-video-world"),
        "local": ROOT / "runs" / "cloud",
    }
    where = where or service()
    if where == "colab" and not Path("/content/drive/MyDrive").exists():
        raise SystemExit("Google Drive is not connected. Run the cell that connects it first.")
    return folders[where]


def copy_new(source, target):
    """Copy files that are new or changed. A stopped copy never leaves half a file."""
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix == ".tmp":
            continue
        other = target / path.relative_to(source)
        facts = path.stat()
        if other.exists():
            old = other.stat()
            if old.st_size == facts.st_size and old.st_mtime >= facts.st_mtime - 2:
                continue
        other.parent.mkdir(parents=True, exist_ok=True)
        temporary = other.with_name(other.name + ".tmp")
        shutil.copy2(path, temporary)
        os.replace(temporary, other)


def summaries(folder):
    """The summary of every run at any depth below a folder, with the folder of the run."""
    found = []
    for path in sorted(Path(folder).rglob("summary.json")):
        try:
            facts = json.loads(path.read_text("utf-8"))
        except ValueError:
            continue
        if isinstance(facts, dict) and {"name", "minutes", "scores"} <= set(facts):
            found.append((path.parent, facts))
    return found


def restore(places, runs):
    """Bring back runs of earlier sessions. Of two copies, the one that trained longer wins."""
    best = {}
    for place in places:
        for folder, facts in summaries(place):
            known = best.get(folder.name)
            if not known or facts["minutes"] > known[1]["minutes"]:
                best[folder.name] = folder, facts
    for name, (folder, facts) in best.items():
        if not (runs / name).exists():
            copy_new(folder, runs / name)
            print(f"Brought back {name}, {facts['minutes']} minutes")


def find_python(check=None):
    """A Python whose PyTorch works here. Without `check`, it must compute on a graphics card."""
    locked = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    errors = []
    for python in (str(locked), sys.executable):
        try:
            test = subprocess.run(
                [python, "-c", check or CHECK_GPU],
                cwd=ROOT,
                env=environment(),
                capture_output=True,
                text=True,
            )
        except OSError as error:
            errors.append(f"{python}: {error}")
            continue
        if test.returncode == 0:
            print("PyTorch:", test.stdout.strip())
            return python
        errors.append(f"{python}: {(test.stderr.strip().splitlines() or ['no message'])[-1]}")
    if check:
        raise SystemExit("No Python here can run the course.\n" + "\n".join(errors))
    raise SystemExit(
        "No Python here can use a graphics card.\n" + "\n".join(errors) + "\n"
        "Colab: Runtime > Change runtime type > T4 GPU. "
        "Kaggle: Settings > Accelerator > GPU T4 x2. A P100 is too old for this PyTorch."
    )


def environment(**more):
    """The settings for our programs. Colab's own MPLBACKEND stops every program that draws."""
    ours = {"PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", "MPLBACKEND": "agg"}
    return {**os.environ, **ours, **more}


def split(command):
    """The words of a command. Quotes keep words together."""
    return [a or b for a, b in re.findall(r"'([^']*)'|(\S+)", command)]


def run(job, session_minutes=SESSION_MINUTES, python=None, store=None, inputs="/kaggle/input"):
    """Run one job, copying its results to the storage. Returns True when it is finished."""
    if job not in JOBS:
        raise SystemExit(f"Unknown job {job!r}. Choose one of: {', '.join(JOBS)}")
    start = time.monotonic()
    python = python or find_python(CHECK_ANY if job in CHAPTERS else None)
    group = "quick-check" if job == "quick check" else "chapters" if job in CHAPTERS else "trials"
    store = Path(store or storage()) / group
    runs = ROOT / "runs" / "cloud-work" / group
    if job == "quick check":  # always starts from nothing
        shutil.rmtree(runs, ignore_errors=True)
    elif group == "trials":
        restore([store, *Path(inputs).rglob("flow-video-world/trials")], runs)
    logs = runs / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{time.strftime('%Y%m%d-%H%M%S')}-{job.replace(' ', '-')}.txt"

    stop = threading.Event()

    def keep_copying():
        while not stop.wait(COPY_EVERY * 60):
            try:
                copy_new(runs, store)
            except OSError as error:  # the training must go on, and the next copy may work
                print(f"Could not copy the results: {error}", flush=True)

    copier = threading.Thread(target=keep_copying, daemon=True)
    copier.start()
    finished = True
    try:
        for command in JOBS[job]:
            words = split(command)
            if words[0].startswith("trials/"):
                words.append("--resume")
                if "--session-minutes" not in words:
                    left = session_minutes - (time.monotonic() - start) / 60
                    if left <= 1:
                        finished = False
                        break
                    words += ["--session-minutes", f"{left:.1f}"]
            finished &= stream([python, *words], log, environment(TRIAL_RUNS=str(runs)))
        if job in CHAPTERS:
            for folder in (ROOT / "runs").glob(f"ch{job[-2:]}*"):
                copy_new(folder, runs / folder.name)
    finally:  # also after an error, or when the learner presses Stop
        stop.set()
        copier.join()
        copy_new(runs, store)
    paused = [f["name"] for _, f in summaries(runs) if not f.get("finished")]
    finished = finished and not paused
    print("\nFINISHED" if finished else "\nNOT FINISHED. Run the same job again to continue it.")
    return finished


def stream(command, log, env):
    """Run a command, and show and save what it prints. True when it ended without an error."""
    print("\n$ python " + " ".join(command[1:]), flush=True)
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    with (
        open(log, "a", encoding="utf-8") as file,
        subprocess.Popen(command, cwd=ROOT, env=env, encoding="utf-8", **options) as process,
    ):
        file.write("$ python " + " ".join(command[1:]) + "\n")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                file.write(line)
                file.flush()
        except BaseException:
            process.terminate()
            raise
    if process.returncode:
        print(f"This command stopped with an error (code {process.returncode}).")
    return process.returncode == 0


def table(store=None):
    """Print one line for each saved run."""
    for folder, facts in summaries(store or storage()):
        state = "passed" if facts.get("passed") else "bar not met"
        state += "" if facts.get("finished") else ", paused"
        speed = f"{facts.get('seconds_per_step')} s per step on {facts.get('machine')}"
        print(f"{folder.parent.name}/{folder.name}: {state}")
        print(f"   {facts['minutes']} minutes, {facts.get('step')} steps, {speed}")
        print(f"   {facts['scores']}")


def pack(store=None):
    """Put the scores, logs, and samples into one small file, without the large models."""
    store = Path(store or storage())
    target = store / "results.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as file:
        for path in sorted(store.rglob("*")):
            if path.is_file() and path.suffix in SMALL:
                file.write(path, path.relative_to(store).as_posix())
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")
    return target


def preview(folder, count=8, scale=3):
    """Save the first sample clips of a run as one moving picture."""
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    if (folder / "samples.npy").exists():
        clips = np.load(folder / "samples.npy")
    elif (folder / "samples.npz").exists():
        clips = np.load(folder / "samples.npz")["frames"]
    else:
        return None
    wide = np.concatenate(list(clips[:count]), axis=2)  # [time, height, width, color]
    big = wide.repeat(scale, 1).repeat(scale, 2)
    pictures = [Image.fromarray(frame) for frame in big]
    target = folder / "samples.gif"
    pictures[0].save(target, save_all=True, append_images=pictures[1:], duration=125, loop=0)
    return target
