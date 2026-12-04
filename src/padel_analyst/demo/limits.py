"""Usage limits of the public demo (docs/DECISIONS.md D-28).

Every message that reaches the model (a new question, or the reply to a
clarifying question) uses one unit of two quotas: one per browser session and
one global per UTC day. Counters live in memory; a restart of the app resets
them, which is acceptable for a demo.
"""

import os
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime

SESSION_LIMIT = 10
DEFAULT_DAILY_LIMIT = 100
DAILY_LIMIT_ENV = "PADEL_DEMO_DAILY_LIMIT"

SESSION_EXHAUSTED = (
    f"Llegaste al máximo de {SESSION_LIMIT} mensajes de esta sesión de la demo. "
    "Para seguir probando, corré el proyecto en tu máquina: las instrucciones están en el repo."
)
DAILY_EXHAUSTED = (
    "La demo llegó al máximo de mensajes de hoy (usa un tier gratuito). "
    "Se reinicia a la medianoche UTC; mientras tanto podés correrla en tu máquina."
)


def utc_today() -> date:
    """Current date in UTC: the day the daily quota counts."""
    return datetime.now(UTC).date()


def daily_limit_from_env() -> int:
    """``PADEL_DEMO_DAILY_LIMIT`` as a positive integer, or the default (100 messages/day)."""
    raw = os.environ.get(DAILY_LIMIT_ENV, "")
    if not raw:
        return DEFAULT_DAILY_LIMIT
    value = int(raw)
    if value < 1:
        raise ValueError(f"{DAILY_LIMIT_ENV} must be a positive integer, got {raw!r}")
    return value


class DailyBudget:
    """A global count of messages per UTC day, safe to share between request threads.

    ``today`` is injectable so tests can move the clock.
    """

    def __init__(self, limit: int, today: Callable[[], date] = utc_today) -> None:
        self.limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        day = self._today()
        if day != self._day:
            self._day, self._used = day, 0

    def take(self) -> bool:
        """Use one message of today's quota. False (and nothing used) when it is spent."""
        with self._lock:
            self._roll()
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def remaining(self) -> int:
        """Messages left today."""
        with self._lock:
            self._roll()
            return self.limit - self._used


def admit(session_used: int, budget: DailyBudget) -> str | None:
    """Check both quotas for one more message. ``None`` if admitted, else the fixed message.

    The session quota is checked first, so a session that is over its limit
    never consumes the shared daily quota.
    """
    if session_used >= SESSION_LIMIT:
        return SESSION_EXHAUSTED
    if not budget.take():
        return DAILY_EXHAUSTED
    return None
