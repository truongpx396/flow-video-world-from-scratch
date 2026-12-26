"""Text rules for everything learners read (contracts/chapter-anatomy.md).

Adapted from Omni-from-Scratch, tools/readability.py (Apache-2.0,
https://github.com/truongpx396/Omni-from-scratch). Changes: reading time, glossary terms, and
rules for code cells work on parsed cells, and section rules moved to tools/check_chapters.py.
"""

import re

MAX_AVERAGE = 20
MAX_SENTENCE = 35
MAX_CODE_LINES = 40
MAX_MINUTES = 60
WORDS_PER_MINUTE = 180
MINUTES_PER_CODE_CELL = 0.5
KNOWN = {"AI", "API", "CPU", "GB", "GPU", "ID", "MB", "OK", "RAM", "US", "PNG", "GIF"}
KNOWN |= {"CC", "BY"}  # the license name CC BY 4.0
KNOWN |= {"LTX"}  # the name of a model, and not short for anything
KNOWN |= {"NVIDIA", "RTX"}  # names of a company and of its graphics cards
ROMAN = {"II", "III", "IV", "VI", "VII", "VIII", "IX"}


def prose(markdown: str) -> list[str]:
    """Lines of running text, without code, tables, headings, formulas, and link targets."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    text = re.sub(r"^\s*```.*?^\s*```", "", text, flags=re.S | re.M)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$\n]+\$", "X", text)
    text = re.sub(r"`[^`\n]*`", "X", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"</?\w[^>]*>", "", text)
    text = re.sub(r"https?://\S+", "LINK", text).replace("LINK", "link")
    return [line for line in text.splitlines() if not re.match(r"\s*(\||#)", line)]


def sentences(lines: list[str]) -> list[str]:
    """Split running text into sentences. Every list item starts a new one."""
    blocks: list[list[str]] = [[]]
    for line in lines:
        item = re.match(r"\s*(?:[-*+]|\d+\.)\s+", line)
        if item or not line.strip():
            blocks.append([])
        blocks[-1].append(line[item.end() :] if item else line.strip().removeprefix("> "))
    found = []
    for block in blocks:
        found += re.split(r"(?<=[.!?:])[*_\")]*\s+(?=[*_\"(]*[A-Z0-9])", " ".join(block).strip())
    return [sentence for sentence in found if sentence.strip()]


def words(text: str) -> int:
    """Number of words, without Markdown signs."""
    return sum(bool(re.search(r"\w", word)) for word in text.split())


def check_text(markdown: str, glossary: str) -> list[str]:
    """Problems with sentence length and unexplained abbreviations."""
    found = sentences(prose(markdown))
    lengths = [words(sentence) for sentence in found]
    problems = [
        f"a sentence has {n} words (at most {MAX_SENTENCE} words): {sentence[:60]}..."
        for n, sentence in zip(lengths, found, strict=True)
        if n > MAX_SENTENCE
    ]
    if lengths and sum(lengths) / len(lengths) > MAX_AVERAGE:
        average = sum(lengths) / len(lengths)
        problems.append(f"sentences have {average:.0f} words on average (at most {MAX_AVERAGE})")
    text = " ".join(found)
    for short in dict.fromkeys(re.findall(r"\b([A-Z]{2,})s?\b", text)):
        if short in KNOWN | ROMAN:
            continue
        first = re.search(rf"\b{short}s?\b", text).start()
        if not text[:first].endswith("(") and not re.match(rf"{short}s? \([a-zA-Z]", text[first:]):
            problems.append(f"explain {short} on first use, like `Full Name ({short})`")
        if not re.search(rf"\b{short}\b", glossary):
            problems.append(f"add {short} to docs/glossary.md")
    return problems


def reading_minutes(cells) -> float:
    """Words at a calm speed, plus time for every code cell."""
    count = sum(words(" ".join(prose(c.source))) for c in cells if c.kind == "markdown")
    return count / WORDS_PER_MINUTE + MINUTES_PER_CODE_CELL * sum(c.kind == "code" for c in cells)


def check_cells(cells) -> list[str]:
    """Problems with the size and place of code cells, and with the reading time."""
    problems = []
    for i, cell in enumerate(cells):
        if cell.kind != "code":
            continue
        name = f"code cell {sum(c.kind == 'code' for c in cells[: i + 1])}"
        lines = len(cell.source.strip().splitlines())
        if lines > MAX_CODE_LINES:
            problems.append(f"{name} has {lines} lines (at most {MAX_CODE_LINES} lines)")
        before = cells[i - 1] if i else None
        if not before or before.kind != "markdown" or not before.source.strip():
            problems.append(f"{name} needs an explanation before it")
    minutes = reading_minutes(cells)
    if minutes > MAX_MINUTES:
        problems.append(f"reading takes {minutes:.0f} minutes (at most {MAX_MINUTES})")
    return problems
