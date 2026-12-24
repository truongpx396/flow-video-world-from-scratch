"""Every code block in the primers runs, and prints what its comments promise."""

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = ["appA_framework_primer", "appB_math_refresher"]


def blocks(page):
    text = (ROOT / "appendices" / page / "README.md").read_text("utf-8")
    return re.findall(r"```python\n(.*?)```", text, re.S)


BLOCKS = [(page, i, code) for page in PAGES for i, code in enumerate(blocks(page), 1)]


def promised(code):
    """Text of the comments that follow a print, on the same line or on the lines below."""
    found = []
    after_print = False
    for line in code.splitlines():
        if line.startswith("print(") and "  #" in line:
            found.append(line.split("  #", 1)[1].strip())
            after_print = False
        elif line.startswith("print("):
            after_print = True
        elif after_print and line.startswith("#"):
            found.append(line[1:].strip())
        else:
            after_print = False
    return found


@pytest.mark.parametrize("page, number, code", BLOCKS, ids=lambda v: str(v)[:12])
def test_block_prints_what_it_says(page, number, code):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"{page} block {number}", "exec"), {"__name__": "block"})
    lines = [line.strip() for line in out.getvalue().splitlines()]
    expected = promised(code)
    assert expected and len(lines) == len(expected), (lines, expected)
    for line, options in zip(lines, expected, strict=True):
        assert line in options.split(" or "), (line, options)
