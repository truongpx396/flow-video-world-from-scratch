"""Make every view of a chapter from its one source, `main.py`.

Adapted from Omni-from-Scratch, tools/build_chapters.py (Apache-2.0,
https://github.com/truongpx396/Omni-from-scratch). Changes: result placeholders, "What changed"
boxes, the ownership and import rules for library files, and the menu of the notebooks.

    python tools/build_chapters.py            # write notebooks, README.md, summary.py, library
    python tools/build_chapters.py --check    # fail if a generated file differs from its source
"""

import argparse
import ast
import difflib
import math
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import jupytext
import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flowworld.core.results import NOT_MEASURED, quote  # noqa: E402
from tools.notebook_parts import (  # noqa: E402
    FOLDED,
    SETUP,
    Entry,
    full_links,
    menu,
    read_entries,
    steps,
)
from tools.readability import reading_minutes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHAPTER_FOLDERS = ("flow", "models", "train", "data")  # the only places chapters may write to
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


class BuildError(Exception):
    """A chapter breaks a rule, so nothing is built."""


@dataclass
class Cell:
    """One cell of `main.py`."""

    kind: str  # "markdown" or "code"
    source: str
    tags: list[str] = field(default_factory=list)

    def tagged(self, name: str) -> list[str]:
        """Values of tags such as `export=...`."""
        return [tag.split("=", 1)[1] for tag in self.tags if tag.startswith(name + "=")]


@dataclass
class Chapter:
    """A chapter folder, its record, and its cells."""

    folder: Path
    record: dict
    cells: list[Cell]

    @property
    def id(self) -> str:
        """The first part of the folder name, such as ch02."""
        return self.folder.name.split("_")[0]


def read_cells(path: Path) -> list[Cell]:
    """Read a Jupytext percent file."""
    notebook = jupytext.reads(path.read_text(encoding="utf-8"), fmt="py:percent")
    return [Cell(c.cell_type, c.source, list(c.metadata.get("tags", []))) for c in notebook.cells]


def load_chapters(root: Path) -> list[Chapter]:
    """Every chapter that has a source, in order."""
    chapters = []
    for path in sorted(root.glob("chapters/*/main.py")):
        record = path.with_name("chapter.toml")
        values = tomllib.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
        chapters.append(Chapter(path.parent, values, read_cells(path)))
    return chapters


# ---- the views ----


def notebook(
    cells: list[Cell],
    here: Entry,
    entries: list[Entry],
    exercises: bool = False,
    on_exercises: bool = False,
) -> str:
    """A notebook without outputs: title, menu, and setup, then the cells, then the next step.

    `exercises` says if the chapter has some, and `on_exercises` if this is their notebook.
    Fixed cell ids keep it the same on every build.
    """
    book = nbformat.v4.new_notebook()
    book.metadata = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    makers = {"markdown": nbformat.v4.new_markdown_cell, "code": nbformat.v4.new_code_cell}

    def add(kind, source, name, **about):
        book.cells.append(makers[kind](source, id=name, metadata=about))

    title, rest = "", list(cells)
    if rest and rest[0].source.startswith("# "):
        title, _, text = rest[0].source.partition("\n")
        rest[0] = Cell("markdown", text.strip("\n"), rest[0].tags)
    way = steps(entries, here, exercises, on_exercises)
    add("markdown", "\n\n".join(filter(None, [title, way, menu(entries, here)])), "menu")
    add("code", SETUP, "setup", **FOLDED)
    for i, cell in enumerate(rest):
        source = cell.source
        if cell.kind == "markdown":
            source = full_links(source, here, exercises)
        add(cell.kind, source, f"cell-{i}", **({"tags": cell.tags} if cell.tags else {}))
    add("markdown", way, "next")
    return nbformat.writes(book) + "\n"


def page(chapter: Chapter, chapters: dict[str, Chapter]) -> str:
    """The page for reading on GitHub and on the website."""
    parts = ["<!-- Generated from main.py. Edit that file instead. -->"]
    for cell in chapter.cells:
        if cell.kind == "markdown":
            parts.append(cell.source)
        elif cell.source.strip():
            parts.append(f"```python\n{cell.source}\n```")
            parts += [what_changed(chapter, cell, c, chapters) for c in cell.tagged("compare")]
    return "\n\n".join(parts).rstrip() + "\n"


def summary(chapter: Chapter) -> str | None:
    """The stand-alone script: all cells tagged `summary`."""
    chosen = [c.source.strip("\n") for c in chapter.cells if "summary" in c.tags]
    if not chosen:
        return None
    body = "\n\n\n".join(chosen)
    if not re.search(r"^def main\(argv=None\)", body, re.M):
        raise BuildError(f"{chapter.folder.name}: a summary cell must define main(argv=None)")
    where = f"chapters/{chapter.folder.name}"
    return (
        f'"""Generated from {where}/main.py. Edit that file instead.\n\n'
        f'Run: python {where}/summary.py --config {where}/configs/smoke.toml\n"""\n\n'
        f'{body}\n\n\nif __name__ == "__main__":\n    raise SystemExit(main())\n'
    )


def library(chapter: Chapter) -> dict[str, str]:
    """{path: source} of the library files that this chapter owns."""
    files: dict[str, list[str]] = {}
    for cell in chapter.cells:
        for path in cell.tagged("export"):
            files.setdefault(path, []).append(cell.source.strip("\n"))
    head = (
        f"# Generated from chapters/{chapter.folder.name}/main.py. Edit that file instead.\n"
        f'"""Library code explained in chapter {chapter.id[2:]}."""\n\n'
    )
    return {path: head + "\n\n\n".join(parts) + "\n" for path, parts in files.items()}


def definition(cells: list[Cell], name: str) -> str | None:
    """The source of the class or function called `name`."""
    for cell in cells:
        if cell.kind != "code" or name not in cell.source:
            continue
        for node in ast.parse(cell.source).body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(cell.source, node)
    return None


def what_changed(chapter: Chapter, cell: Cell, compare: str, chapters: dict[str, Chapter]) -> str:
    """A box with the lines that differ from an earlier version (FR-011)."""
    other, _, name = compare.partition(":")
    old = definition(chapters[other].cells, name) if other in chapters else None
    new = definition([cell], name)
    if old is None or new is None:
        raise BuildError(f"{chapter.folder.name}: cannot compare `{name}` with {other}: not found")
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=1))[2:]
    shown = "\n".join(line for line in lines if not line.startswith("@@"))
    title = f"**What changed** compared with `{name}` in chapter {other[2:]}"
    head = f"<details>\n<summary>What changed</summary>\n\n{title}:"
    return f"{head}\n\n```diff\n{shown}\n```\n\n</details>"


def fill_results(text: str, chapter: Chapter, root: Path) -> str:
    """Replace `{{result:id.metric}}` with the measured range and a link to its file."""

    def show(match):
        value = quote(match[1], root / "results")
        if value == NOT_MEASURED:
            return value
        return f"[{value}](../../results/{match[1].split('.')[0]}.json)"

    return re.sub(r"\{\{result:([\w.-]+)\}\}", show, text)


def quiz_text(questions: list[dict]) -> str:
    """The questions of quiz.toml. Each answer is folded, so that nobody reads it too early."""
    parts = []
    for number, q in enumerate(questions, 1):
        letters = [f"{chr(65 + i)}. {option}" for i, option in enumerate(q["options"])]
        right = letters[q["answer"] - 1][:2]
        parts.append(
            f"**Question {number}.** {q['question']}\n\n"
            + "\n".join(f"- {line}" for line in letters)
            + f"\n\n<details>\n<summary>Show the answer</summary>\n\n**{right}** "
            f"{q['explanation']}\n\n</details>"
        )
    return "\n\n".join(parts)


def fill_page(text: str, chapter: Chapter, root: Path) -> str:
    """Replace all `{{...}}` marks: results, reading time, last-checked date, and the quiz."""
    text = fill_results(text, chapter, root)
    minutes = 5 * math.ceil(reading_minutes(chapter.cells) / 5)
    text = text.replace("{{reading_minutes}}", str(minutes))
    text = text.replace("{{last_checked}}", str(chapter.record.get("last_checked", "never")))
    path = chapter.folder / "quiz.toml"
    if "{{quiz}}" in text and path.exists():
        questions = tomllib.loads(path.read_text(encoding="utf-8")).get("questions", [])
        try:
            text = text.replace("{{quiz}}", quiz_text(questions))
        except (KeyError, IndexError):
            pass  # tools/check_chapters.py names the mistake in quiz.toml
    return text


# ---- the rules for library files (data-model.md, section 6) ----


def check_library(chapters: list[Chapter]) -> None:
    """One owner per file, allowed folders only, and imports only from needed chapters."""
    owners: dict[str, Chapter] = {}
    for chapter in chapters:
        files = library(chapter)
        if sorted(files) != sorted(chapter.record.get("exports", [])):
            raise BuildError(
                f"{chapter.folder.name}: `exports` in chapter.toml must list {sorted(files)}"
            )
        for path in files:
            if not re.fullmatch(rf"flowworld/({'|'.join(CHAPTER_FOLDERS)})/\w+\.py", path):
                raise BuildError(f"{chapter.folder.name}: chapters may not write {path}")
            if path in owners:
                names = f"{owners[path].folder.name} and {chapter.folder.name}"
                raise BuildError(f"{path} has two owners: {names}. Add a new file instead")
            owners[path] = chapter

    needs = {c.id: c.record.get("needs", []) for c in chapters}

    def allowed(chapter_id: str, seen: set[str]) -> set[str]:
        """The chapter itself, what it needs, and what those need."""
        if chapter_id not in seen:
            seen.add(chapter_id)
            for other in needs.get(chapter_id, []):
                allowed(other, seen)
        return seen

    for chapter in chapters:
        for path, source in library(chapter).items():
            for module in imported(source):
                owner = owners.get(module.replace(".", "/") + ".py")
                if owner and owner.id not in allowed(chapter.id, set()):
                    raise BuildError(
                        f"{path} imports {module} from {owner.id}, "
                        f"but {chapter.id} does not list it in `needs`"
                    )


def imported(source: str) -> set[str]:
    """Names of all modules that a file imports."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return found


# ---- everything together ----


def render_all(root: Path) -> dict[Path, str]:
    """{path: content} of every generated file."""
    chapters = load_chapters(root)
    check_library(chapters)
    by_id = {chapter.id: chapter for chapter in chapters}
    entries = read_entries(root)
    out: dict[Path, str] = {}
    for chapter in chapters:
        filled = Chapter(
            chapter.folder,
            chapter.record,
            [
                Cell(c.kind, fill_page(c.source, chapter, root), c.tags)
                if c.kind == "markdown"
                else c
                for c in chapter.cells
            ],
        )
        here = next(e for e in entries if root / e.path == chapter.folder)
        path = chapter.folder / "exercises.py"
        out[chapter.folder / "main.ipynb"] = notebook(filled.cells, here, entries, path.exists())
        if path.exists():
            out[path.with_suffix(".ipynb")] = notebook(
                read_cells(path), here, entries, on_exercises=True
            )
        out[chapter.folder / "README.md"] = page(filled, by_id)
        script = summary(chapter)
        if script:
            out[chapter.folder / "summary.py"] = script
        for path, source in library(chapter).items():
            out[root / path] = source
    return out


def stale(files: dict[Path, str], root: Path) -> list[str]:
    """Names of generated files that are missing or different from their source."""
    return [
        path.relative_to(root).as_posix()
        for path, text in sorted(files.items())
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]


def write(files: dict[Path, str], root: Path) -> list[str]:
    """Write only what changed, and return the names."""
    changed = stale(files, root)
    for name in changed:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[path], encoding="utf-8", newline="\n")
    return changed


def run_tool(render, argv: list[str] | None, about: str) -> int:
    """The command line shared by the build tools: write, or only `--check`."""
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("--check", action="store_true", help="only check, and write nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help="project folder")
    args = parser.parse_args(argv)
    try:
        files = render(args.root)
    except BuildError as error:
        print(f"Cannot build: {error}")
        return 1
    if args.check:
        old = stale(files, args.root)
        for name in old:
            print(f"out of date: {name}")
        print(f"{len(files) - len(old)} of {len(files)} generated files match their sources")
        return 1 if old else 0
    for name in write(files, args.root):
        print(f"wrote {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Build all chapters."""
    return run_tool(render_all, argv, "Build every view of every chapter.")


if __name__ == "__main__":
    raise SystemExit(main())
