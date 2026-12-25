"""Run all code cells of a chapter page in order, as a learner would in the notebook.

Used to test every **Expected output**, and to make the pictures of a chapter from its own code.
"""

import contextlib
import io
import re
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_chapters import read_cells  # noqa: E402


def run_page(path: Path, on_show: Callable[[object], None] | None = None) -> tuple[list, dict]:
    """Run `main.py`. Returns [(first line, printed text, promised text)] and all its names.

    `on_show` gets each figure that the page shows. Cells tagged `skip-smoke` are left out.
    """
    cells, names, results = read_cells(path), {"__name__": "page"}, []
    old_show, old_backend = plt.show, plt.get_backend()
    plt.switch_backend("agg")

    def show():
        if on_show:
            on_show(plt.gcf())
        plt.close("all")

    plt.show = show
    try:
        for i, cell in enumerate(cells):
            if cell.kind != "code" or "skip-smoke" in cell.tags:
                continue
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(cell.source, f"{path.parent.name}, cell {i}", "exec"), names)
            after = cells[i + 1].source if i + 1 < len(cells) else ""
            first = cell.source.strip().splitlines()[0]
            results.append((first, printed.getvalue().strip(), promised(after)))
    finally:
        plt.show = old_show
        plt.switch_backend(old_backend)
    return results, names


def promised(markdown: str) -> str | None:
    """The text after **Expected output**: a code block, or inline code on the same line."""
    match = re.match(r"\*\*Expected output:\*\*(.*)", markdown)
    if not match:
        return None
    inline = re.match(r"\s*`([^`]+)`", match[1])
    if inline:
        return inline[1]
    block = re.match(r"[^\n]*\n\n```text\n(.*?)\n```", markdown, re.S)
    return block[1] if block else None


def same_output(printed: str, expected: str, allowed: float = 0.1) -> bool:
    """The words must be equal. Numbers with a decimal point may differ a little."""
    number = r"-?\d+\.\d+"
    if re.sub(number, "#", printed) != re.sub(number, "#", expected):
        return False
    pairs = zip(re.findall(number, printed), re.findall(number, expected), strict=True)
    return all(abs(float(a) - float(b)) <= allowed + 1e-9 for a, b in pairs)
