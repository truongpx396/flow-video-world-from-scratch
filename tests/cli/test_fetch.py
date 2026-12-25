"""Downloads: a wrong checksum is deleted, a missing file is explained, and no network is used."""

import hashlib
import io
import urllib.error

import pytest

from flowworld.cli.fetch import FetchError, fetch, main, published

GOOD = b"the right file"
FILES = {"https://a.example/x.safetensors": GOOD, "https://b.example/x.safetensors": b"broken"}


def open_url(url, timeout):
    if url not in FILES:
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
    return io.BytesIO(FILES[url])


def entry(*urls):
    digest = hashlib.sha256(GOOD).hexdigest()
    facts = {"id": "ch11/causal", "license": "Apache-2.0", "bytes": len(GOOD)}
    return facts | {"sha256": digest, "urls": list(urls)}


def test_a_good_file_is_saved_and_not_downloaded_again(tmp_path):
    path = fetch(entry("https://a.example/x.safetensors"), tmp_path, open_url)
    assert path == tmp_path / "ch11/causal.safetensors" and path.read_bytes() == GOOD

    def never(*_, **__):
        raise AssertionError("downloaded twice")

    assert fetch(entry("https://a.example/x.safetensors"), tmp_path, never) == path
    path.write_bytes(b"damaged later")
    assert fetch(entry("https://a.example/x.safetensors"), tmp_path, open_url).read_bytes() == GOOD


def test_a_wrong_checksum_is_deleted_and_reported(tmp_path):
    with pytest.raises(FetchError, match="wrong checksum"):
        fetch(entry("https://b.example/x.safetensors"), tmp_path, open_url)
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_a_missing_file_is_reported_and_the_next_link_is_tried(tmp_path):
    with pytest.raises(FetchError, match="404"):
        fetch(entry("https://a.example/gone.safetensors"), tmp_path, open_url)
    links = ("https://a.example/gone.safetensors", "https://a.example/x.safetensors")
    assert fetch(entry(*links), tmp_path, open_url).read_bytes() == GOOD


def test_other_kinds_of_links_are_refused(tmp_path):
    with pytest.raises(FetchError, match="https"):
        fetch(entry("file:///etc/hosts"), tmp_path, open_url)


def test_the_command_explains_itself(tmp_path, capsys):
    assert main([]) == 0
    manifest = tmp_path / "manifest.toml"
    lines = ['[[checkpoint]]\nid = "ch11/causal"\nlicense = "Apache-2.0"', f"bytes = {len(GOOD)}"]
    lines += [f'sha256 = "{hashlib.sha256(GOOD).hexdigest()}"']
    lines += ['urls = ["https://a.example/x.safetensors"]']
    manifest.write_text("\n".join(lines))
    assert list(published(manifest)) == ["ch11/causal"]
    assert main(["ch99/none"], manifest) == 2
    assert "ch11/causal" in capsys.readouterr().out
    options = {"folder": tmp_path / "files", "open_url": open_url}
    assert main(["ch11/causal"], manifest, **options) == 0
    manifest.write_text(manifest.read_text().replace("a.example/x", "a.example/gone"))
    options["folder"] = tmp_path / "other"
    assert main(["ch11/causal"], manifest, **options) == 1
