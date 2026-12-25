"""`flowworld play`: the warning for slow models, the address, and clear errors."""

import pytest

from flowworld.cli.play import advice, frame_ms, main


class Serve:
    """Stands in for the real server, and remembers how it was started."""

    def __init__(self, problem=None):
        self.problem = problem

    def __call__(self, app, **options):
        self.app, self.options = app, options
        if self.problem:
            raise self.problem


def test_only_this_computer_can_open_the_page(capsys):
    serve = Serve()
    assert main([], serve=serve) == 0
    assert serve.options["host"] == "127.0.0.1" and serve.options["port"] == 8000
    shown = capsys.readouterr().out
    assert "http://localhost:8000" in shown and "network" not in shown


def test_an_open_host_is_announced(capsys):
    serve = Serve()
    assert main(["--host", "0.0.0.0", "--port", "8123"], serve=serve) == 0
    assert serve.options["host"] == "0.0.0.0"
    shown = capsys.readouterr().out
    assert "http://localhost:8123" in shown and "over the network" in shown


def test_the_browser_opens_only_if_wanted():
    with_browser, without = Serve(), Serve()
    main([], serve=with_browser)
    main(["--no-browser"], serve=without)
    assert len(with_browser.app.on_startup) == len(without.app.on_startup) + 1


def test_a_slow_model_gets_a_warning():
    assert "Warning" not in advice(60, 10)
    slow = advice(250, 10)
    assert "Warning" in slow and "4.0 frames per second" in slow


def test_the_time_ignores_the_slow_start():
    class World:
        def __init__(self):
            self.calls = 0

        def step(self, action):
            import time

            self.calls += 1
            time.sleep(0.08 if self.calls <= 4 else 0.001)

    assert frame_ms(World()) < 40


def test_a_missing_model_is_a_clear_error(tmp_path, capsys):
    assert main([str(tmp_path / "ch12")], serve=Serve()) == 2
    assert "no trained model" in capsys.readouterr().err


def test_a_busy_port_is_a_clear_error(capsys):
    assert main([], serve=Serve(OSError("address already in use"))) == 1
    assert "another --port" in capsys.readouterr().err


def test_impossible_frame_rates_are_refused():
    with pytest.raises(SystemExit):
        main(["--fps", "0"], serve=Serve())
