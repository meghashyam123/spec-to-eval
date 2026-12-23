from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from allowance import DAILY_BUDGET, FREE_RUNS, RESERVE, Allowance, NoFreeRuns

DAY = date(2026, 12, 23)


def test_visitors_are_counted_separately():
    a = Allowance()
    for _ in range(FREE_RUNS):
        a.start("x", DAY)
        a.finish("x", 0.001)
    with pytest.raises(NoFreeRuns, match="your 5 free runs"):
        a.start("x", DAY)
    a.start("y", DAY)


def test_daily_budget_stops_everyone_until_tomorrow():
    a = Allowance()
    a.start("x", DAY)
    a.finish("x", DAILY_BUDGET)
    with pytest.raises(NoFreeRuns, match="Today's"):
        a.start("y", DAY)
    assert a.left("y") == FREE_RUNS
    a.start("y", date(2026, 12, 24))


def test_many_runs_at_once_cannot_pass_the_budget():
    a = Allowance()

    def attempt(i):
        try:
            a.start(f"v{i}", DAY)
            return 1
        except NoFreeRuns:
            return 0

    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(attempt, range(200))) * RESERVE <= DAILY_BUDGET + 1e-9


def test_free_run_that_cost_nothing_is_returned():
    a = Allowance()
    a.start("x", DAY)
    a.finish("x", 0)
    assert a.left("x") == FREE_RUNS
