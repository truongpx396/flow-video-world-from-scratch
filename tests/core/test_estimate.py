"""The estimate printed before every run (FR-030)."""

from flowworld.core.estimate import Estimate, estimate_training, seconds_per_step


def test_time_is_steps_times_speed_but_never_above_the_limit():
    assert estimate_training(seconds=0.5, steps=1200, max_hours=1).minutes == 10
    assert estimate_training(seconds=0.5, steps=120_000, max_hours=1).minutes == 60


def test_cost_uses_the_hourly_price():
    assert estimate_training(seconds=1, steps=7200, max_hours=9, usd_per_hour=0.5).cost_usd == 1.0
    assert estimate_training(seconds=1, steps=7200, max_hours=9).cost_usd == 0


def test_text_names_all_four_and_never_invents_a_number():
    text = str(Estimate(minutes=95, memory_gb=None, download_mb=0, cost_usd=0))
    assert "1 h 35 min" in text and "memory: not yet measured" in text
    assert "download: none" in text and "cost: none" in text
    assert "12.5 GB" in str(Estimate(minutes=1, memory_gb=12.5))


def test_warm_up_steps_are_not_counted():
    clock = iter([0.0, 2.0, 4.0, 6.0]).__next__
    calls = []
    assert seconds_per_step(lambda: calls.append(1), warmup=2, repeats=3, clock=clock) == 2.0
    assert len(calls) == 5
