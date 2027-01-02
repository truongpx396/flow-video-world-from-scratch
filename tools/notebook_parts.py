"""What only the notebooks get: a menu of all chapters, a setup cell, and links that work anywhere.

Colab and Kaggle open one notebook without the rest of the project. So a notebook needs full
addresses for its pictures and links, and a cell that downloads the course.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO = "https://github.com/truongpx396/flow-video-world-from-scratch"
GITHUB = f"{REPO}/blob/main/"
RAW = REPO.replace("github.com", "raw.githubusercontent.com") + "/main/"
COLAB = REPO.replace("github.com", "colab.research.google.com/github") + "/blob/main/"
KAGGLE = f"https://kaggle.com/kernels/welcome?src={GITHUB}"
PICTURES = (".png", ".gif", ".jpg", ".svg")
PART_NAMES = {
    "0": "Start",
    "I": "Part I. Flow to video",
    "II": "Part II. Efficient and controllable",
    "III": "Part III. World models",
    "IV": "Part IV. Sound",
    "V": "Part V. Pro",
    "appendix": "Appendices (pages on GitHub)",
}
NOTE = f"""**Good to know**

- A name opens the notebook on Google Colab. The small link next to it opens it on Kaggle.
- Each notebook starts on its own empty machine. So run its setup cell first. Files from other \
chapters are not there.
- Files are lost when the session ends. For a long run, use the \
[cloud notebook]({COLAB}notebooks/cloud_start.ipynb). It saves your results.
- On your own computer, open the notebooks in the folder `chapters/` instead."""

# These packages are in pyproject.toml, but Colab or Kaggle may not have them.
SETUP = f'''\
# @title Setup: run this first on Colab or Kaggle {{ display-mode: "form" }}
# On your own computer, this cell does nothing.
import os
import subprocess
import sys

if "COLAB_RELEASE_TAG" in os.environ or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
    REPO = "{REPO}"
    FOLDER = "/tmp/flow-video-world"
    if not os.path.exists(FOLDER):
        if subprocess.run(["git", "clone", "--quiet", "--depth", "1", REPO, FOLDER]).returncode:
            raise SystemExit("Could not download the course. On Kaggle, switch Internet on.")
    packages = ["aiohttp", "av", "jsonschema", "safetensors"]
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *packages], check=True)
    os.chdir(FOLDER)
    if FOLDER not in sys.path:
        sys.path.insert(0, FOLDER)
    print("Ready. For a command on this page, write !python instead of uv run python,")
    print("and !python -m flowworld instead of uv run flowworld.")'''
# Hides the code of the setup cell on Colab, Kaggle, and Jupyter. It still runs.
FOLDED = {"cellView": "form", "_kg_hide-input": True, "jupyter": {"source_hidden": True}}


@dataclass
class Entry:
    """One line of the menu."""

    path: str  # its folder, such as chapters/ch04_transformer
    title: str
    part: str
    status: str

    @property
    def number(self) -> str:
        """04 for a chapter, and A for an appendix."""
        return self.path.split("/")[1].split("_")[0].removeprefix("ch").removeprefix("app")


def read_entries(root: Path) -> list[Entry]:
    """Every chapter with a source, then every appendix, in order."""
    folders = [path.parent for path in sorted(root.glob("chapters/*/main.py"))]
    folders += [path.parent for path in sorted(root.glob("appendices/*/README.md"))]
    entries = []
    for folder in folders:
        path = folder / "chapter.toml"
        record = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        part = "appendix" if folder.parent.name == "appendices" else record.get("part", "0")
        name = folder.relative_to(root).as_posix()
        entries.append(Entry(name, record.get("title", ""), part, record.get("status", "draft")))
    return entries


def link(entry: Entry, here: Entry, label: str, file: str = "main.ipynb") -> str:
    """The links to a notebook or an appendix.

    A released chapter never links to an unfinished one (principle X). Learners cannot find a
    draft yet, so drafts may link to each other. That lets reviewers walk through the course.
    """
    if entry.status != "released" and here.status == "released":
        return f"{label} (coming)"
    if entry.part == "appendix":
        return f"[{label}]({GITHUB}{entry.path}/README.md)"
    where = f"{entry.path}/{file}"
    return f"[{label}]({COLAB}{where}) <sub>[Kaggle]({KAGGLE}{where})</sub>"


def steps(entries: list[Entry], here: Entry, exercises: bool, on_exercises: bool) -> str:
    """One line: the chapter before, this one, its exercises, and the next chapter."""
    chapters = [entry for entry in entries if entry.part != "appendix"]
    place = chapters.index(here)
    name = f"Chapter {here.number}"
    line = []
    if on_exercises:
        line += [f"← {link(here, here, name)}", "**Exercises**"]
        line.append(f"[Solutions]({GITHUB}{here.path}/solutions.py)")
    else:
        if place > 0:
            before = chapters[place - 1]
            line.append(f"← {link(before, here, f'Chapter {before.number}')}")
        line.append(f"**{name}**")
        if exercises:
            line.append(link(here, here, "Exercises", "exercises.ipynb"))
    if place + 1 < len(chapters):
        after = chapters[place + 1]
        line.append(f"{link(after, here, f'Chapter {after.number}')} →")
    return " · ".join(line)


def menu(entries: list[Entry], here: Entry) -> str:
    """The folded list of all chapters and appendices."""
    lines = ["<details>\n<summary>All chapters</summary>"]
    for part, name in PART_NAMES.items():
        rows = []
        for entry in entries:
            label = f"{entry.number} {entry.title}"
            if entry.part == part:
                rows.append(f"- **{label}**" if entry == here else f"- {link(entry, here, label)}")
        if rows:
            lines.append(f"**{name}**\n\n" + "\n".join(rows))
    return "\n\n".join([*lines, NOTE, "</details>"])


def full_links(text: str, here: Entry, has_exercises: bool = False) -> str:
    """Replace links to files of the project by full addresses. Code stays as it is."""

    def address(match):
        target = match[1]
        if re.match(r"[a-z]+:|#", target):
            return match[0]
        parts = here.path.split("/")
        while target.startswith("../"):
            target = target.removeprefix("../")
            parts.pop()
        base = RAW if target.endswith(PICTURES) else GITHUB
        return f"]({base}{'/'.join([*parts, target])})"

    if has_exercises:
        notebook = f"[exercises.ipynb]({COLAB}{here.path}/exercises.ipynb)"
        text = text.replace("[exercises.py](exercises.py)", notebook)
    pieces = re.split(r"(^[ \t]*```.*?^[ \t]*```|`[^`\n]*`)", text, flags=re.S | re.M)
    pieces[::2] = [re.sub(r"\]\(([^)\s]+)\)", address, piece) for piece in pieces[::2]]
    return "".join(pieces)
