"""Stop rule for proof experiments: stop once finishing is solved and the
time no longer improves."""

from src.training import ConvergenceCheck


def feed(check, steps, finished, time):
    check.add_episode(steps, finished, time)


def test_keeps_going_while_not_every_run_finishes():
    c = ConvergenceCheck(window=50_000, min_gain=0.1)
    for k in range(1, 101):
        feed(c, 1000 * k, finished=(k % 2 == 0), time=12.0)
    assert not c.should_stop()


def test_keeps_going_while_still_getting_faster():
    c = ConvergenceCheck(window=50_000, min_gain=0.1)
    for k in range(1, 101):                     # 13 s -> 12 s over 100k steps
        feed(c, 1000 * k, finished=True, time=13.0 - k / 100)
    assert not c.should_stop()


def test_stops_when_all_finish_and_time_is_flat():
    c = ConvergenceCheck(window=50_000, min_gain=0.1)
    for k in range(1, 101):
        feed(c, 1000 * k, finished=True, time=11.80 - 0.0002 * k)
    assert c.should_stop()


def test_needs_two_full_windows_first():
    c = ConvergenceCheck(window=50_000, min_gain=0.1)
    for k in range(1, 60):
        feed(c, 1000 * k, finished=True, time=11.8)
    assert not c.should_stop()
