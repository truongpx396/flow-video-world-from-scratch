"""Keep a copy of a long run in a cloud storage, and bring it back on another machine.

`tools/cloud.py` uses this file. It needs only the standard library.

A training saves its model every few minutes. Google Drive moves each deleted file to the trash,
and the trash counts as used storage for 30 days. So we never delete a saved model there. We write
over two files in turns. When a copy stops halfway, the other file is still complete.
"""

import io
import json
import os
import shutil
import time
import zipfile

SAVES = ("save-1.zip", "save-2.zip")
NOTE = "copied.json"  # says when this copy of a run was made
LEFT_OUT = ("checkpoints", "messy")  # the first goes into the two files, the second is made again


def copy_new(source, target, leave_out=()):
    """Copy files that are new or changed. A stopped copy never leaves half a file."""
    for path in sorted(source.rglob("*")):
        inside = path.relative_to(source)
        if not path.is_file() or path.suffix == ".tmp" or set(inside.parts) & set(leave_out):
            continue
        other = target / inside
        try:
            facts = path.stat()
            if other.exists():
                old = other.stat()
                if old.st_size == facts.st_size and old.st_mtime >= facts.st_mtime - 2:
                    continue
            other.parent.mkdir(parents=True, exist_ok=True)
            temporary = other.with_name(other.name + ".tmp")
            shutil.copy2(path, temporary)
            os.replace(temporary, other)
        except FileNotFoundError:
            if path.exists():
                raise  # the storage is gone. Otherwise, the program removed its file just now


def read_save(path):
    """(time of the training's save, the open file), or None if the file is missing or damaged."""
    try:
        file = zipfile.ZipFile(io.BytesIO(path.read_bytes()))
        return None if file.testzip() else (float(file.comment), file)
    except (OSError, ValueError, zipfile.BadZipFile):
        return None


def newest_save(folder):
    """The newer one of the two files that is complete, as (time, open file), or None."""
    complete = [save for save in (read_save(folder / name) for name in SAVES) if save]
    return max(complete, key=lambda save: save[0], default=None)


def pack_checkpoint(last, tries=5):
    """One checkpoint as (time, bytes). The training may replace it while we read it."""
    for _ in range(tries):
        try:
            before = {path.name: path.stat().st_mtime_ns for path in last.iterdir()}
            memory = io.BytesIO()
            # Weights hardly get smaller in a zip file, so they go in as they are.
            with zipfile.ZipFile(memory, "w", strict_timestamps=False) as file:
                for name in sorted(before):
                    file.write(last / name, name)
                saved = max(before.values()) / 1e9
                file.comment = repr(saved).encode()
            if before == {path.name: path.stat().st_mtime_ns for path in last.iterdir()}:
                return saved, memory.getvalue()
        except (OSError, ValueError):  # it was replaced just now
            pass
        time.sleep(0.5)
    return None


def keep_checkpoint(last, target, known):
    """Write a new checkpoint over the older one of the two files. `known` remembers their times."""
    packed = pack_checkpoint(last)
    times = known.setdefault(
        target, {name: (read_save(target / name) or (0.0,))[0] for name in SAVES}
    )
    if not packed or packed[0] <= max(times.values()) + 0.001:
        return
    name = min(SAVES, key=times.get)
    target.mkdir(parents=True, exist_ok=True)
    times[name] = 0.0  # not complete until the last byte is written
    (target / name).write_bytes(packed[1])
    times[name] = packed[0]


def keep_run(run, target, known):
    """Copy a run folder while the training goes on."""
    if not run.exists():
        return
    for last in sorted(run.rglob("checkpoints/**/last")):
        keep_checkpoint(last, target / last.parent.relative_to(run), known)
    target.mkdir(parents=True, exist_ok=True)
    copy_new(run, target, LEFT_OUT)
    (target / NOTE).write_text(json.dumps({"time": time.time()}))


def copied_at(folder):
    """When a copy was made, or 0 if there is none."""
    try:
        return float(json.loads((folder / NOTE).read_text("utf-8"))["time"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def bring_back(places, run):
    """Rebuild a run folder from its newest copy. Returns False if there is none."""
    newest = max(places, key=copied_at, default=None)
    if run.exists() or newest is None or not copied_at(newest):
        return False
    half = run.with_name(run.name + ".half")
    shutil.rmtree(half, ignore_errors=True)
    copy_new(newest, half, LEFT_OUT)
    for settings in list(half.rglob("settings.json")):  # empty folders were not copied
        for name in ("samples", "checkpoints"):
            (settings.parent / name).mkdir(exist_ok=True)
    for folder in sorted({path.parent for path in newest.rglob("save-?.zip")}):
        save = newest_save(folder)
        if save:
            save[1].extractall(half / folder.relative_to(newest) / "last")
            for path in (half / folder.relative_to(newest) / "last").iterdir():
                os.utime(path, (save[0], save[0]))  # so it is not copied again
    os.replace(half, run)
    return True
