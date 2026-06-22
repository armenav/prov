"""A small, dependency-free circuit breaker.

The breaker protects a callable (here, the simulated tools) from being
hammered while it is failing. It has three states:

- ``CLOSED``: calls flow through normally. Consecutive failures are counted.
- ``OPEN``: the failure threshold was reached; calls fail fast with
  :class:`CircuitBreakerError` without invoking the protected callable.
- ``HALF_OPEN``: after a cooldown the breaker allows a single trial call. If
  it succeeds the breaker closes; if it fails the breaker re-opens.

The clock is injectable (``time_func``) so behaviour can be tested
deterministically.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerError(RuntimeError):
    """Raised when a call is rejected because the breaker is open."""


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        reset_timeout: float = 30.0,
        time_func: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._time = time_func

        self._failure_count = 0
        self._opened_at: float | None = None
        self._state = CircuitState.CLOSED

    @property
    def state(self) -> CircuitState:
        """Current state, accounting for an elapsed cooldown.

        Reading the state while ``OPEN`` will transition the breaker to
        ``HALF_OPEN`` once the cooldown has elapsed.
        """
        if self._state is CircuitState.OPEN and self._cooldown_elapsed():
            self._state = CircuitState.HALF_OPEN
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    def _cooldown_elapsed(self) -> bool:
        if self._opened_at is None:
            return False
        return (self._time() - self._opened_at) >= self.reset_timeout

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._time()

    def _close(self) -> None:
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = None

    def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """Invoke ``func`` through the breaker.

        Raises :class:`CircuitBreakerError` if the breaker is open. Re-raises
        any exception thrown by ``func`` after recording the failure.
        """
        current = self.state  # may flip OPEN -> HALF_OPEN

        if current is CircuitState.OPEN:
            raise CircuitBreakerError(
                f"Circuit '{self.name}' is open; call rejected."
            )

        try:
            result = func(*args, **kwargs)
        except Exception:
            self._record_failure()
            raise

        self._record_success()
        return result

    def _record_failure(self) -> None:
        # A failure during a half-open trial immediately re-opens.
        if self._state is CircuitState.HALF_OPEN:
            self._failure_count += 1
            self._open()
            return

        self._failure_count += 1
        if self._failure_count >= self.failure_threshold:
            self._open()

    def _record_success(self) -> None:
        self._close()
