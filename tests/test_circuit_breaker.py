"""Unit tests for the circuit breaker."""

from __future__ import annotations

import pytest

from agent.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
)


class Clock:
    """A controllable monotonic clock for deterministic time tests."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def boom():
    raise RuntimeError("boom")


def test_starts_closed_and_passes_through():
    breaker = CircuitBreaker("t", failure_threshold=3, reset_timeout=10)
    assert breaker.state is CircuitState.CLOSED
    assert breaker.call(lambda x: x + 1, 1) == 2
    assert breaker.state is CircuitState.CLOSED


def test_opens_after_threshold_failures():
    breaker = CircuitBreaker("t", failure_threshold=3, reset_timeout=10)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            breaker.call(boom)
    assert breaker.state is CircuitState.OPEN


def test_open_breaker_short_circuits_without_calling():
    breaker = CircuitBreaker("t", failure_threshold=1, reset_timeout=10)
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    assert breaker.state is CircuitState.OPEN

    calls = {"n": 0}

    def tracked():
        calls["n"] += 1
        return "ok"

    with pytest.raises(CircuitBreakerError):
        breaker.call(tracked)
    assert calls["n"] == 0  # protected function was never invoked


def test_half_open_after_timeout_then_closes_on_success():
    clock = Clock()
    breaker = CircuitBreaker(
        "t", failure_threshold=1, reset_timeout=30, time_func=clock
    )
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    assert breaker.state is CircuitState.OPEN

    clock.advance(31)
    assert breaker.state is CircuitState.HALF_OPEN  # cooldown elapsed

    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state is CircuitState.CLOSED


def test_half_open_failure_reopens():
    clock = Clock()
    breaker = CircuitBreaker(
        "t", failure_threshold=1, reset_timeout=30, time_func=clock
    )
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    clock.advance(31)
    assert breaker.state is CircuitState.HALF_OPEN

    with pytest.raises(RuntimeError):
        breaker.call(boom)
    assert breaker.state is CircuitState.OPEN


def test_success_resets_failure_count():
    breaker = CircuitBreaker("t", failure_threshold=3, reset_timeout=10)
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    breaker.call(lambda: "ok")  # success resets the counter
    with pytest.raises(RuntimeError):
        breaker.call(boom)
    assert breaker.state is CircuitState.CLOSED
