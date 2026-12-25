"""Reused parts need an exact version, a license, and an allowed purpose (FR-053, FR-061)."""

from pathlib import Path

import pytest

from tools.component_records import PART_FIELDS, check_components

ROOT = Path(__file__).resolve().parents[2]
GOOD = {
    "id": "some-part",
    "source": "https://example.org/part",
    "revision": "a" * 40,
    "purpose": "video_compression",
    "license": "Apache-2.0",
    "limits": "none found",
    "taught_in": "ch07",
    "scratch_option": "flowworld/own.py",
}


def problems(folder, *parts):
    (folder / "flowworld").mkdir(exist_ok=True)
    (folder / "flowworld/own.py").touch()
    lines = []
    for part in parts:
        lines += ["[[parts]]", *(f'{name} = "{value}"' for name, value in part.items())]
    (folder / "flowworld/components.toml").write_text("\n".join(lines), encoding="utf-8")
    return check_components(folder)


def test_our_own_list_is_fine():
    assert check_components(ROOT) == []


def test_a_good_part_passes(tmp_path):
    assert problems(tmp_path, GOOD) == []


@pytest.mark.parametrize("name", PART_FIELDS)
def test_every_field_is_required_and_filled(name, tmp_path):
    assert any(name in p for p in problems(tmp_path, {k: v for k, v in GOOD.items() if k != name}))
    assert any(name in p for p in problems(tmp_path, GOOD | {name: ""}))


@pytest.mark.parametrize(
    "change, text",
    [
        ({"revision": "main"}, "40 characters"),
        ({"source": "http://example.org"}, "https"),
        ({"purpose": "training"}, "purpose must be"),
        ({"purpose": "training_features"}, "ch08 only"),
        ({"purpose": "practitioner"}, "appG only"),
        ({"purpose": "evaluation"}, "ch21 only"),
        ({"scratch_option": "nowhere.py"}, "not found"),
    ],
)
def test_wrong_values_are_refused(change, text, tmp_path):
    assert any(text in p for p in problems(tmp_path, GOOD | change))


def test_features_for_training_are_fine_in_chapter_08(tmp_path):
    part = GOOD | {"purpose": "training_features", "taught_in": "ch08"}
    assert problems(tmp_path, part) == []


def test_the_same_id_twice_is_refused(tmp_path):
    assert any("twice" in p for p in problems(tmp_path, GOOD, GOOD))
