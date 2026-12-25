"""Every code cell of every chapter runs, and prints what its **Expected output** promises."""

from pathlib import Path

import pytest

from tools.run_page import promised, run_page, same_output

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted(ROOT.glob("chapters/*/main.py"))


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.parent.name)
def test_page_prints_what_it_promises(path):
    results, _ = run_page(path)
    assert results
    for first_line, printed, expected in results:
        if printed or expected:
            assert expected is not None, f"no expected text after `{first_line}`: {printed}"
            assert same_output(printed, expected), f"`{first_line}` printed:\n{printed}"


def test_promised_text_is_found_in_a_block_or_in_the_line():
    assert promised("**Expected output:** `6`\n\nMore.") == "6"
    assert promised("**Expected output:** may differ.\n\n```text\na\nb\n```\n") == "a\nb"
    assert promised("**Expected output:**\n\n![a picture](x.png)\n\n```text\nlater\n```") is None
    assert promised("Something else") is None


def test_only_decimal_numbers_may_differ_a_little():
    assert same_output("loss 1.31", "loss 1.28")
    assert same_output("loss 1.1", "loss 1.0")
    assert not same_output("loss 1.31", "loss 1.52")
    assert not same_output("steps 4", "steps 5")
    assert not same_output("lose 1.31", "loss 1.31")
