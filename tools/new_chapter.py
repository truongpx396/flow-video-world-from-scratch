"""Start a new chapter from templates/chapter, and list what is still missing.

Adapted from Omni-from-Scratch, tools/new_chapter.py (Apache-2.0,
https://github.com/truongpx396/Omni-from-scratch). Changes: the marks of our own template, a
check of all names before anything is written, and the list of missing parts at the end.

    python tools/new_chapter.py ch05 video --title "From pictures to video"
"""

import argparse
import datetime
import keyword
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_chapters import ROOT, BuildError, render_all, write  # noqa: E402
from tools.check_chapters import check_course  # noqa: E402
from tools.records import PARTS  # noqa: E402

TEMPLATE = ROOT / "templates" / "chapter"
SLICES = {"0": 1, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}


def find_mistake(chapter: str, slug: str, title: str | None, root: Path) -> str | None:
    """Why this chapter cannot be made, or None. Nothing is written before this check."""
    if chapter.startswith("app"):
        return "There is no template for an appendix. Copy the form of a folder in appendices/."
    if not re.fullmatch(r"ch\d\d", chapter):
        return "The first word must be a chapter number, such as ch05."
    if not any(int(chapter[2:]) in numbers for numbers in PARTS.values()):
        return (
            f"The Chapter Map in the spec has no {chapter}. Change the spec and records.py first."
        )
    if not re.fullmatch(r"[a-z][a-z0-9_]*", slug) or keyword.iskeyword(slug):
        return "The short name needs small letters, numbers, and _, and no word of Python itself."
    if title and re.search(r'["\\\n]|TODO', title):
        return "The title may not contain quotation marks, backslashes, or TODO."
    for folder in sorted(root.glob(f"chapters/{chapter}_*")):
        return f"The chapter {folder.name} already has this number."
    if (root / "flowworld" / "models" / f"{slug}.py").exists():
        return f"flowworld/models/{slug}.py exists already. Choose another short name."
    return None


def fill_names(folder: Path, chapter: str, slug: str, title: str | None) -> None:
    """Replace the marks of the template that we already know."""
    part = next(part for part, numbers in PARTS.items() if int(chapter[2:]) in numbers)
    for path in (*folder.rglob("*.py"), *folder.rglob("*.toml")):
        text = path.read_text(encoding="utf-8")
        text = text.replace("chNN", chapter).replace("Chapter NN", f"Chapter {chapter[2:]}")
        text = text.replace("my_topic", slug)
        if title:
            text = text.replace("TODO(title)", title)
        if path.name == "chapter.toml":
            today = datetime.date.today().isoformat()
            text = re.sub(r'^part = "\w+"', f'part = "{part}"', text, flags=re.M)
            text = re.sub(r"^slice = \d", f"slice = {SLICES[part]}", text, flags=re.M)
            text = re.sub(r"^last_checked = .*", f"last_checked = {today}", text, flags=re.M)
            if chapter <= "ch02":  # chapter 02 is not an earlier chapter for these
                text = text.replace('needs = ["ch02"]', "needs = []")
        path.write_text(text, encoding="utf-8", newline="\n")


def create(chapter: str, slug: str, title: str | None, root: Path) -> list[str]:
    """Copy, fill in the names, and build. Returns what is still missing."""
    folder = root / "chapters" / f"{chapter}_{slug}"
    shutil.copytree(TEMPLATE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    try:
        fill_names(folder, chapter, slug, title)
        files = render_all(root)
    except BuildError:
        shutil.rmtree(folder)  # it was made a moment ago, so nobody's work is in it
        raise
    write(files, root)
    return [p.what for p in check_course(root) if p.where == f"chapters/{folder.name}"]


def main(argv: list[str] | None = None) -> int:
    """Make the chapter, and say what to do next."""
    parser = argparse.ArgumentParser(description="Start a new chapter from the template.")
    parser.add_argument("chapter", help="its number, such as ch05")
    parser.add_argument("slug", help="a short name for the folder, such as video")
    parser.add_argument("--title", help="the title on the page")
    parser.add_argument("--root", type=Path, default=ROOT, help="project folder")
    args = parser.parse_args(argv)
    mistake = find_mistake(args.chapter, args.slug, args.title, args.root)
    if mistake:
        print(mistake)
        return 2
    try:
        missing = create(args.chapter, args.slug, args.title, args.root)
    except BuildError as error:
        print(f"Nothing was made, because the course cannot be built: {error}")
        return 2
    print(f"Made chapters/{args.chapter}_{args.slug}, as a draft. Still missing:")
    print("\n".join(f"- {what}" for what in missing))
    print("Next: read templates/README.md, and write the tests first.")
    print("See this list again with: uv run python tools/check_chapters.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
