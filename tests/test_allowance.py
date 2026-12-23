from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

import allowance
from allowance import FREE_RUNS, LARGEST_RUN, REQUESTS_PER_DAY, REQUESTS_PER_MINUTE, Allowance, NoFreeRuns, allowed_in

DAY = date(2026, 12, 23)


def test_visitors_are_counted_separately():
    a = Allowance()
    for _ in range(FREE_RUNS):
        a.start("x", DAY)
        a.finish("x", 1, failed=False)
    with pytest.raises(NoFreeRuns, match="your 5 free runs"):
        a.start("x", DAY)
    a.start("y", DAY)


def test_daily_limit_stops_everyone_until_tomorrow():
    a = Allowance()
    a.start("x", DAY)
    a.finish("x", REQUESTS_PER_DAY, failed=False)
    with pytest.raises(NoFreeRuns, match="Today's"):
        a.start("y", DAY)
    assert a.left("y") == FREE_RUNS
    a.start("y", date(2026, 12, 24))


def test_many_runs_at_once_cannot_pass_the_daily_limit():
    a = Allowance()

    def attempt(i):
        try:
            a.start(f"v{i}", DAY)
            return 1
        except NoFreeRuns:
            return 0

    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(attempt, range(200))) == REQUESTS_PER_DAY // LARGEST_RUN


def test_failed_run_is_given_back_but_its_requests_still_count():
    a = Allowance()
    a.start("x", DAY)
    a.finish("x", 3, failed=True)
    assert a.left("x") == FREE_RUNS
    assert a._requests == 3


def test_requests_are_spread_out_under_the_minute_limit(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(allowance.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(allowance.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    a, times = Allowance(), []
    for _ in range(REQUESTS_PER_MINUTE * 3):
        a.wait_turn()
        times.append(clock[0])
        clock[0] += 0.5
    for i in range(len(times) - REQUESTS_PER_MINUTE):
        assert times[i + REQUESTS_PER_MINUTE] - times[i] >= 60


@pytest.mark.parametrize("zone,ok", [
    ("America/New_York", True), ("Asia/Calcutta", True), ("Asia/Kolkata", True), ("Australia/Sydney", True),
    ("Europe/London", False), ("Europe/Zurich", False), ("Atlantic/Reykjavik", False), ("Atlantic/Canary", False),
    ("Asia/Nicosia", False), ("Indian/Reunion", False), ("UTC", False), ("", False), (None, False),
])  # fmt: skip
def test_regions(zone, ok):
    assert allowed_in(zone) is ok
