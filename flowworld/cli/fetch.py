"""`flowworld fetch ID`: download a published file, and check that it is the right one."""

import argparse
import hashlib
import os
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "artifacts/manifest.toml"
DOWNLOADS = ROOT / ".cache/flowworld"
MB = 1_000_000


class FetchError(Exception):
    """The file could not be downloaded. The message says why."""


def published(manifest: Path = MANIFEST) -> dict[str, dict]:
    """{id: entry} of everything that can be downloaded."""
    record = tomllib.loads(manifest.read_text(encoding="utf-8"))
    return {entry["id"]: entry for kind in ("checkpoint", "data") for entry in record.get(kind, [])}


def place_of(entry: dict, folder: Path = DOWNLOADS) -> Path:
    """Where the file is kept on this computer."""
    ending = Path(entry["urls"][0].split("?")[0]).suffix
    return folder / f"{entry['id']}{ending}"


def fingerprint(path: Path) -> str:
    """The sha256 of a file. If one byte differs, it is another number."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(entry: dict, folder: Path = DOWNLOADS, open_url=urllib.request.urlopen) -> Path:
    """Return the file, and download it first if needed. A wrong file is deleted."""
    path = place_of(entry, folder)
    if path.exists() and fingerprint(path) == entry["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary, problems = path.with_name(path.name + ".part"), []
    for url in entry["urls"]:
        if not url.startswith("https://"):
            problems.append(f"{url}: only https links are allowed")
            continue
        try:
            with open_url(url, timeout=60) as source, open(temporary, "wb") as target:
                while block := source.read(MB):
                    target.write(block)
                    if target.tell() > entry["bytes"]:
                        break  # larger than announced, so it cannot be the right file
            if fingerprint(temporary) == entry["sha256"]:
                os.replace(temporary, path)
                return path
            problems.append(f"{url}: wrong checksum, so the download was deleted")
        except OSError as error:  # no connection, or no such file
            problems.append(f"{url}: {error}")
        finally:
            temporary.unlink(missing_ok=True)
    raise FetchError(f"could not download {entry['id']}:\n  " + "\n  ".join(problems))


def main(argv: list[str] | None = None, manifest: Path = MANIFEST, **options) -> int:
    parser = argparse.ArgumentParser(prog="flowworld fetch", description=__doc__)
    parser.add_argument("id", nargs="?", help="what to download. Without it, list everything")
    name, entries = parser.parse_args(argv).id, published(manifest)
    if name not in entries:
        if name:
            print(f"There is no `{name}`.", file=sys.stderr)
        print("Files you can download:" if entries else "Nothing is published yet.")
        for entry in entries.values():
            print(f"  {entry['id']}  {entry['bytes'] / MB:.1f} MB  {entry['license']}")
        return 2 if name else 0
    entry = entries[name]
    print(f"{name}: {entry['bytes'] / MB:.1f} MB | license: {entry['license']} | cost: none")
    try:
        print(f"Saved and checked: {fetch(entry, **options)}")
    except FetchError as error:
        print(error, file=sys.stderr)
        return 1
    return 0
