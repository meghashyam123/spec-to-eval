"""Free runs for visitors without an API key, paid for by the app's owner.

Counts are held in memory, so they start again if the app restarts. The prepaid balance on the
owner's API account is the final limit on spending.
"""

import threading
from datetime import date

FREE_RUNS = 5  # per visitor
DAILY_BUDGET = 0.50  # dollars a day, across all visitors
RESERVE = 0.08  # dollars set aside while a run is in progress; above what one run can cost


class NoFreeRuns(Exception):
    """Says in plain words why a free run can't start."""


class Allowance:
    def __init__(self):
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}
        self._day: date | None = None
        self._spent = 0.0

    def left(self, visitor: str) -> int:
        return max(0, FREE_RUNS - self._used.get(visitor, 0))

    def start(self, visitor: str, today: date) -> None:
        """Count a run and set money aside, or raise NoFreeRuns."""
        with self._lock:
            if today != self._day:
                self._day, self._spent = today, 0.0
            if self.left(visitor) == 0:
                raise NoFreeRuns(
                    f"You've used your {FREE_RUNS} free runs. To keep going, paste your own API key in the "
                    "sidebar. Demo Mode and the cost calculator are still free."
                )
            if self._spent + RESERVE > DAILY_BUDGET:
                raise NoFreeRuns(
                    "Today's free runs have all been used. Come back tomorrow, paste your own API key in the "
                    "sidebar, or turn on Demo Mode."
                )
            self._used[visitor] = self._used.get(visitor, 0) + 1
            self._spent += RESERVE

    def finish(self, visitor: str, cost: float) -> None:
        """Swap the reserved money for the real cost. A run that cost nothing is given back."""
        with self._lock:
            self._spent = max(0.0, self._spent - RESERVE + cost)
            if cost == 0:
                self._used[visitor] -= 1
