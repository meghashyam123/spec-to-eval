"""Free runs for visitors without an API key, using Google's free Gemini service.

The limits below keep the app inside Google's free limits. Counts are held in memory, so they
start again if the app restarts. Google enforces its own limits either way.
"""

import threading
import time
from collections import deque
from datetime import date

FREE_RUNS = 5  # per visitor
# Google's free limits for gemini-3.5-flash-lite were reported as 500 requests a day and
# 15 a minute in late 2026. These stay a little below. Check yours at aistudio.google.com/rate-limit
REQUESTS_PER_DAY = 450
REQUESTS_PER_MINUTE = 14
LARGEST_RUN = 12  # requests: write the tests, answer ten of them, judge them together

# Google's terms allow only its paid service for users in the EEA, Switzerland and the UK, so free
# runs are off there. The browser's time zone is the best signal available. All of Europe is left
# out to be safe, and so is any zone that doesn't name a region.
_ALLOWED_REGIONS = ("America/", "Asia/", "Africa/", "Australia/", "Pacific/", "Indian/", "US/", "Canada/")
_EXCLUDED_ZONES = {
    "Asia/Nicosia", "Asia/Famagusta", "Africa/Ceuta", "America/Cayenne", "America/Guadeloupe",
    "America/Martinique", "America/Marigot", "Indian/Reunion", "Indian/Mayotte",
}  # fmt: skip


def allowed_in(time_zone: str | None) -> bool:
    return bool(time_zone) and time_zone.startswith(_ALLOWED_REGIONS) and time_zone not in _EXCLUDED_ZONES


class NoFreeRuns(Exception):
    """Says in plain words why a free run can't start."""


class Allowance:
    def __init__(self):
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}
        self._day: date | None = None
        self._requests = 0
        self._recent: deque[float] = deque()

    def left(self, visitor: str) -> int:
        return max(0, FREE_RUNS - self._used.get(visitor, 0))

    def start(self, visitor: str, today: date) -> None:
        """Count a run and set requests aside for it, or raise NoFreeRuns."""
        with self._lock:
            if today != self._day:
                self._day, self._requests = today, 0
            if self.left(visitor) == 0:
                raise NoFreeRuns(
                    f"You've used your {FREE_RUNS} free runs. To keep going, paste your own API key in the "
                    "sidebar. Demo Mode and the cost calculator are still free."
                )
            if self._requests + LARGEST_RUN > REQUESTS_PER_DAY:
                raise NoFreeRuns(
                    "Today's free runs have all been used. Come back tomorrow, paste your own API key in the "
                    "sidebar, or turn on Demo Mode."
                )
            self._used[visitor] = self._used.get(visitor, 0) + 1
            self._requests += LARGEST_RUN

    def finish(self, visitor: str, requests: int, failed: bool) -> None:
        """Swap the requests set aside for the number really made. A failed run is given back."""
        with self._lock:
            self._requests = max(0, self._requests - LARGEST_RUN + requests)
            if failed:
                self._used[visitor] -= 1

    def wait_turn(self) -> None:
        """Pause until one more request fits under the per-minute limit, shared by all visitors."""
        while True:
            with self._lock:
                now = time.monotonic()
                while self._recent and now - self._recent[0] >= 60:
                    self._recent.popleft()
                if len(self._recent) < REQUESTS_PER_MINUTE:
                    self._recent.append(now)
                    return
                pause = 60 - (now - self._recent[0])
            time.sleep(pause)
