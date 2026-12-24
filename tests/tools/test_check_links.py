"""Outside links are tried once a week. Only links that are surely gone count as broken."""

import http.server
import threading

import pytest

from tools.check_links import check, collect


class Site(http.server.BaseHTTPRequestHandler):
    """/ok works, /gone does not, /busy asks us to wait, /get-only refuses HEAD requests."""

    def do_HEAD(self):
        codes = {"/ok": 200, "/gone": 404, "/busy": 429, "/get-only": 405}
        self.send_response(codes[self.path])
        self.end_headers()

    def do_GET(self):
        self.send_response(200 if self.path in ("/ok", "/get-only") else 404)
        self.end_headers()

    def log_message(self, *_):
        pass


@pytest.fixture
def site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_answers_are_sorted_into_fine_broken_and_unsure(site):
    assert check(f"{site}/ok") == "ok"
    assert check(f"{site}/get-only") == "ok"
    assert check(f"{site}/gone").startswith("broken")
    assert check(f"{site}/busy").startswith("unsure")


def test_a_site_that_does_not_exist_is_unsure():
    assert check("http://127.0.0.1:9/nothing", timeout=1).startswith("unsure")


def test_links_come_from_learner_pages_but_not_from_code(tmp_path):
    (tmp_path / "docs").mkdir()
    page = "[a](https://a.example/x) ![b](https://b.example/y.png)\n```\nhttps://c.example\n```\n"
    (tmp_path / "docs" / "one.md").write_text(page + "[again](https://a.example/x#part)")
    (tmp_path / "README.md").write_text("[wiki](https://d.example/w_(z))")
    links = collect(tmp_path)
    assert set(links) == {"https://a.example/x", "https://b.example/y.png", "https://d.example/w_(z)"}
    assert links["https://a.example/x"] == ["docs/one.md"]
