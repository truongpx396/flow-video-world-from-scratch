"""Check every chapter and every other page that learners read, and name what is missing.

Adapted from Omni-from-Scratch, tools/check_chapters.py (Apache-2.0,
https://github.com/truongpx396/Omni-from-scratch). Changes: the chapter parts, records, and
accessibility rules of this course (contracts/chapter-anatomy.md), and checks of other pages.

    python tools/check_chapters.py            # gaps in drafts are listed, but do not fail
    python tools/check_chapters.py --strict   # they fail too
"""

import argparse
import ast
import datetime
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flowworld.core.config import ConfigError, load_config  # noqa: E402
from flowworld.core.results import read_result  # noqa: E402
from tools.build_chapters import ROOT, Cell, load_chapters  # noqa: E402
from tools.component_records import check_components  # noqa: E402
from tools.failure_records import check_failures  # noqa: E402
from tools.readability import check_cells, check_text, prose, sentences, words  # noqa: E402
from tools.records import check_chapter, read_toml  # noqa: E402

SECTIONS = (
    "What you will make",
    "At a glance",
    "Break it on purpose",
    "Common problems",
    "In real models",
    "Scale-up path",
    "Recap",
    "Check yourself",
    "Exercises",
    "Further reading",
    "Feedback",
)
FILES = ("main.ipynb", "README.md", "summary.py", "configs/smoke.toml", "exercises.py")
FILES += ("exercises.ipynb", "solutions.py", "quiz.toml", "failures.toml", "tests/test_smoke.py")
SOUNDS = (".wav", ".mp3", ".ogg", ".flac")
MAX_MEDIA_MB = 3
MAX_AGE_DAYS = 183
LINKS_ONLY = {"docs/resources.md"}  # a list of links, not running text
GENERATED = {"docs/targets.md", "docs/failure_gallery.md"}


@dataclass
class Problem:
    """One thing to fix, and where."""

    where: str
    what: str
    draft: bool = False

    def __str__(self) -> str:
        return f"{'draft, to do: ' if self.draft else ''}{self.where}: {self.what}"


def anchors(markdown: str) -> set[str]:
    """Link targets of all headings, as GitHub makes them."""
    found = set()
    for title in re.findall(r"^#+ (.+)$", markdown, re.M):
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
        found.add(re.sub(r"[^\w\- ]", "", plain.lower()).strip().replace(" ", "-"))
    return found


def section(markdown: str, title: str) -> str | None:
    """The text below a `## title` heading."""
    match = re.search(rf"^## {re.escape(title)}\s*$(.*?)(?=^## |\Z)", markdown, re.M | re.S)
    return match[1] if match else None


# ---- links, pictures, and sounds: the same for all pages ----


def check_links(markdown: str, folder: Path, root: Path, status: dict[str, str]) -> list[str]:
    """Problems with links inside the project, and with missing text descriptions."""
    problems = []
    text = re.sub(r"^\s*```.*?^\s*```", "", markdown, flags=re.S | re.M)
    text = re.sub(r"`[^`\n]*`", "", text)
    for picture, label, target in re.findall(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", text):
        if picture and not label.strip():
            problems.append(f"the picture {target} needs a text description")
        if re.match(r"[a-z]+:", target):
            continue
        name, _, heading = target.partition("#")
        path = (folder / name).resolve() if name else None
        if path and not path.exists():
            problems.append(f"broken link: {target}")
            continue
        if heading and (path is None or path.suffix == ".md"):
            page = path.read_text(encoding="utf-8") if path else markdown
            if heading not in anchors(page):
                problems.append(f"broken link: {target} (no such heading)")
        if path and not path.is_relative_to(root.resolve()):
            problems.append(f"link leaves the project: {target}")
        elif path:
            part = [*path.relative_to(root.resolve()).parts, "", ""][1]
            if part != folder.name and status.get(part, "released") != "released":
                problems.append(f"link to a chapter that is not released: {part}")
    for block in re.split(r"\n\s*\n", text):
        for sound in re.findall(r"[\w./-]+(?:" + "|".join(map(re.escape, SOUNDS)) + ")", block):
            if "![" not in block:
                problems.append(f"the sound {sound} needs a picture next to it, such as a waveform")
    return problems


# ---- one chapter ----


def check_parts(cells: list[Cell], chapter_id: str) -> list[str]:
    """Problems with the required sections of `main.py` (FR-008)."""
    text = "\n\n".join(c.source for c in cells if c.kind == "markdown")
    problems = []
    for name, limit, unit in (("In one sentence", 30, "words"), ("Everyday analogy", 3, "")):
        match = re.search(rf"\*\*{name}:\*\*(.*?)(?:\n\s*\n|\Z)", text, re.S)
        if not match:
            problems.append(f"missing part: {name}")
        elif unit and words(match[1]) > limit:
            problems.append(f"{name} has {words(match[1])} words (at most {limit} words)")
        elif not unit and len(sentences(prose(match[1]))) > limit:
            problems.append(f"{name} has more than {limit} sentences")
    exempt = {"In real models"} if chapter_id in ("ch00", "ch01") else set()
    found = {name: section(text, name) for name in SECTIONS}
    problems += [f"missing part: {n}" for n, body in found.items() if body is None]
    titles = [t for t in re.findall(r"^## (.+?)\s*$", text, re.M) if t in SECTIONS]
    if not any(body is None for body in found.values()) and titles != list(SECTIONS):
        problems.append(f"the parts must be in this order: {', '.join(SECTIONS)}")
    rules = (
        ("What you will make", r"!\[", 1, "needs a picture"),
        ("At a glance", r"\{\{reading_minutes\}\}", 1, "needs {{reading_minutes}}"),
        ("At a glance", r"\{\{last_checked\}\}", 1, "needs {{last_checked}}"),
        ("Check yourself", r"\{\{quiz\}\}", 1, "needs {{quiz}}"),
        ("Common problems", r"^\|(?!\s*-)", 4, "needs a table with at least 3 rows"),
        ("In real models", r"\]\(https?://", 1, "needs a link to an open model"),
        ("Further reading", r"resources\.md", 3, "needs at least 3 links to docs/resources.md"),
    )
    for name, pattern, least, message in rules:
        body = found[name]
        if body and name not in exempt and len(re.findall(pattern, body, re.M)) < least:
            problems.append(f"{name} {message}")
    if found["Recap"] and len(re.findall(r"^\s*(?:[-*]|\d+\.)\s", found["Recap"], re.M)) != 5:
        problems.append("Recap needs exactly 5 points")
    return problems


def unfinished_parts(source: str) -> list[str]:
    """Names of the parts of `main.py` that still contain the mark TODO, in order."""
    part, found = "title", []
    for line in source.splitlines():
        if line.startswith("# ## "):
            part = line[5:].split("TODO")[0].strip(" .")
            part = f"section {part.split('.')[0]}" if part[:1].isdigit() else part
        if "TODO" in line and part not in found:
            found.append(part)
    return found


def check_unfinished(folder: Path) -> list[str]:
    """Files that still contain the mark TODO. Generated files repeat their source, so skip them."""
    files = [p for kind in ("*.py", "*.toml") for p in folder.rglob(kind) if p.name != "summary.py"]
    problems = []
    for path in sorted(files):
        text = path.read_text(encoding="utf-8")
        if "TODO" in text:
            name = path.relative_to(folder).as_posix()
            where = f" ({', '.join(unfinished_parts(text))})" if name == "main.py" else ""
            problems.append(f"unfinished text: TODO in {name}{where}")
    return problems


def prints_something(source: str) -> bool:
    """True if running the cell shows a result: a call or value outside any function."""
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return True
    return any(
        isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant) for node in body
    )


def check_outputs(cells: list[Cell]) -> list[str]:
    """Every cell that shows something is followed by what the learner should see."""
    problems = []
    for i, cell in enumerate(cells):
        after = cells[i + 1].source if i + 1 < len(cells) else ""
        if cell.kind == "code" and prints_something(cell.source):
            if "**Expected output" not in after[:200]:
                line = cell.source.strip().splitlines()[0][:50]
                problems.append(f"add **Expected output** after the cell that starts with `{line}`")
    return problems


def check_quiz(path: Path) -> list[str]:
    """3 to 5 questions, each with options, a right answer, and an explanation."""
    questions = read_toml(path).get("questions", [])
    problems = [] if 3 <= len(questions) <= 5 else ["quiz.toml needs 3 to 5 questions"]
    for number, q in enumerate(questions, 1):
        missing = {"question", "options", "answer", "explanation"} - set(q)
        problems += [f"quiz.toml: question {number} has no {name}" for name in sorted(missing)]
        if not missing and q["answer"] not in range(1, len(q["options"]) + 1):
            problems.append(f"quiz.toml: the answer of question {number} is not one of its options")
    return problems


def check_record(record: dict, folder: Path, root: Path, today: datetime.date) -> list[str]:
    """Problems with chapter.toml that need other files: links, results, and dates."""
    problems = []
    resources = root / "docs" / "resources.md"
    titles = re.findall(r"^#+ (.+?)\s*$", resources.read_text(encoding="utf-8"), re.M)
    problems += [
        f"references: no heading `{name}` in docs/resources.md"
        for name in record["references"]
        if name not in titles
    ]
    if (today - record["last_checked"]).days > MAX_AGE_DAYS and record["status"] == "released":
        problems.append("last_checked is more than 6 months ago")
    if record["part"] == "appendix":
        return problems
    glossary = read_glossary(root).lower()
    problems += [
        f"ideas: `{idea}` is not in docs/glossary.md"
        for idea in record["ideas"]
        if f"**{idea.lower()}" not in glossary
    ]
    for run in record["runs"]:
        if not (folder / "configs" / run["config"]).exists():
            problems.append(f"runs: configs/{run['config']} not found")
        if read_result(run["result"], root / "results") is None:
            problems.append(f"runs: {run['result']} is not yet measured")
    manifest = root / "artifacts" / "manifest.toml"
    published = read_toml(manifest).get("checkpoint", []) if manifest.exists() else []
    known = {entry["id"]: entry for entry in published}
    wanted = list(record["starts_from"])
    for path in sorted((folder / "configs").glob("*.toml")):
        try:
            wanted.append(load_config(path).train.start_from)
        except ConfigError as error:
            problems.append(f"configs/{path.name}: {error}")
    for name in filter(None, dict.fromkeys(wanted)):
        if name not in known:
            problems.append(f"the checkpoint {name} is not in artifacts/manifest.toml")
        elif not known[name].get("license"):
            problems.append(f"the checkpoint {name} has no license")
    return problems


def check_colors(sources: list[str], root: Path) -> list[str]:
    """Only colors from the shared list, which color-blind learners can tell apart."""
    page = root / "docs" / "conventions.md"
    text = page.read_text(encoding="utf-8") if page.exists() else ""
    allowed = {c.upper() for c in re.findall(r"#[0-9a-fA-F]{6}\b", text)}
    used = {c.upper() for source in sources for c in re.findall(r"#[0-9a-fA-F]{6}\b", source)}
    return [f"the color {c} is not in docs/conventions.md" for c in sorted(used - allowed)]


def read_glossary(root: Path) -> str:
    """The glossary, or nothing if it does not exist yet."""
    path = root / "docs" / "glossary.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def check_one_chapter(chapter, root: Path, status: dict, today: datetime.date) -> list[str]:
    """All problems of one chapter."""
    folder, name = chapter.folder, chapter.id
    problems = check_chapter(chapter.record, folder.name)
    record_is_fine = not problems

    files = list(FILES)
    trains = "ch02" <= name <= "ch16"
    if trains:
        files.append("configs/laptop.toml")
    if name != "ch00":
        files.append("tests/test_correct.py")
    if trains or name == "ch01":
        files.append("tests/test_tiny_batch.py")
    problems += [f"missing file: {f}" for f in files if not (folder / f).is_file()]

    problems += check_parts(chapter.cells, name)
    problems += check_outputs(chapter.cells)
    problems += check_cells(chapter.cells)
    text = "\n\n".join(c.source for c in chapter.cells if c.kind == "markdown")
    questions = read_toml(folder / "quiz.toml") if (folder / "quiz.toml").is_file() else {}
    quiz = [str(v) for q in questions.get("questions", []) for v in q.values() if type(v) is str]
    running = "\n\n".join([text, *quiz]).replace("TODO", "")  # the next check names those
    problems += check_text(running, read_glossary(root))
    problems += check_unfinished(folder)
    problems += check_links(text, folder, root, status)
    images = [p.read_text(encoding="utf-8") for p in folder.glob("media/*.svg")]
    problems += check_colors([c.source for c in chapter.cells if c.kind == "code"] + images, root)
    size = sum(p.stat().st_size for p in folder.glob("media/**/*") if p.is_file()) / 1e6
    if size > MAX_MEDIA_MB:
        problems.append(f"media/ has {size:.1f} MB (at most {MAX_MEDIA_MB})")

    for part in ("exercises.py", "solutions.py"):
        if (folder / part).is_file():
            body = (folder / part).read_text(encoding="utf-8")
            levels = ("easy", "core", "stretch")
            problems += [f"{part} has no ({w}) part" for w in levels if f"({w})" not in body]
    if (folder / "quiz.toml").is_file():
        problems += check_quiz(folder / "quiz.toml")
    if (folder / "failures.toml").is_file():
        problems += check_failures(read_toml(folder / "failures.toml"), folder)
    if record_is_fine:
        problems += check_record(chapter.record, folder, root, today)
    return problems


# ---- the whole course ----


def check_course(root: Path, today: datetime.date | None = None) -> list[Problem]:
    """All problems of all chapters, appendices, and other learner pages."""
    today = today or datetime.date.today()
    records = {}
    for path in (*root.glob("chapters/*/chapter.toml"), *root.glob("appendices/*/chapter.toml")):
        records[path.parent.name] = read_toml(path)
    status = {name: record.get("status", "") for name, record in records.items()}
    problems = []

    def add(where: str, found: list[str], state: str = "ready") -> None:
        draft = state in ("draft", "planned")
        problems.extend(Problem(where, what, draft) for what in dict.fromkeys(found))

    for chapter in load_chapters(root):
        found = check_one_chapter(chapter, root, status, today)
        add(f"chapters/{chapter.folder.name}", found, status.get(chapter.folder.name, ""))
    for name in sorted(n for n in records if n.startswith("app")):
        found = check_chapter(records[name], name)
        found = found or check_record(records[name], root / "appendices" / name, root, today)
        add(f"appendices/{name}", found, status[name])

    glossary = read_glossary(root)
    pages = [root / "README.md", root / "CONTRIBUTING.md", root / "leaderboard" / "README.md"]
    pages += root.glob("docs/*.md")
    pages += root.glob("appendices/*/README.md")
    for path in sorted(p for p in pages if p.exists()):
        name = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        found = check_links(text, path.parent, root, {} if name in GENERATED else status)
        if name not in LINKS_ONLY | GENERATED:
            found += check_text(text, glossary)
        add(name, found, status.get(path.parent.name, "ready"))

    add("flowworld/components.toml", check_components(root))
    for name in ("LICENSE", "LICENSE-text", "NOTICE"):
        if (root / "pyproject.toml").exists() and not (root / name).exists():
            add(name, ["missing license file"])
    return problems


def main(argv: list[str] | None = None) -> int:
    """Print every problem. Fail if a finished page has one."""
    parser = argparse.ArgumentParser(description="Check chapters and other learner pages.")
    parser.add_argument("--strict", action="store_true", help="gaps in drafts fail too")
    parser.add_argument("--root", type=Path, default=ROOT, help="project folder")
    args = parser.parse_args(argv)
    try:
        problems = check_course(args.root)
    except tomllib.TOMLDecodeError as error:
        print(f"A TOML file cannot be read: {error}")
        return 1
    for problem in problems:
        print(problem)
    failing = [p for p in problems if args.strict or not p.draft]
    print(f"{len(failing)} problems to fix, {len(problems) - len(failing)} open points in drafts")
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
