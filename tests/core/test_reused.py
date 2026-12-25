"""Optional parts: a clear message without the packages, and the exact version with them."""

import sys
from types import SimpleNamespace

import pytest

from flowworld.core.reused import NotInstalled, load_reused, reused_part


def test_without_the_group_the_message_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)  # as if it were not installed
    with pytest.raises(NotInstalled, match="uv sync --group compare"):
        load_reused("t5-small", "transformers", "T5EncoderModel")


def test_with_the_group_the_exact_version_is_loaded(monkeypatch, capsys):
    calls = []

    class Fake:
        @staticmethod
        def from_pretrained(address, **options):
            calls.append((address, options))
            return "the part"

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(T5EncoderModel=Fake))
    assert load_reused("t5-small", "transformers", "T5EncoderModel", subfolder="x") == "the part"
    revision = reused_part("t5-small")["revision"]
    assert calls == [("google-t5/t5-small", {"revision": revision, "subfolder": "x"})]
    assert "Apache-2.0" in capsys.readouterr().out


def test_unknown_parts_are_errors():
    with pytest.raises(ValueError, match="wan22-vae"):
        reused_part("something")


def test_the_course_itself_never_imports_the_optional_packages():
    """Only `load_reused` may touch them, so everybody can use the course without them."""
    from pathlib import Path

    import flowworld
    import flowworld.models.dit  # noqa: F401

    for path in Path(flowworld.__file__).parent.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for package in ("transformers", "diffusers"):
            assert f"import {package}" not in source and f"from {package}" not in source, path
