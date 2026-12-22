import time
from dataclasses import dataclass


@dataclass
class _State:
    status: str = "closed"
    failures: int = 0
    opened_at: float = 0.0


class CircuitBreaker:
    """Per-provider circuit breaker: closed -> open -> half_open -> closed."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._states: dict[str, _State] = {}

    def _state(self, name: str) -> _State:
        if name not in self._states:
            self._states[name] = _State()
        return self._states[name]

    def allow(self, name: str) -> bool:
        state = self._state(name)
        if state.status == "closed":
            return True
        if state.status == "open":
            if (time.monotonic() - state.opened_at) >= self.recovery_timeout:
                state.status = "half_open"
                return True
            return False
        # Allow a single probe while half_open; next failure reopens immediately.
        return True

    def record_success(self, name: str) -> None:
        state = self._state(name)
        state.status = "closed"
        state.failures = 0
        state.opened_at = 0.0

    def record_failure(self, name: str) -> None:
        state = self._state(name)
        if state.status == "half_open":
            state.status = "open"
            state.opened_at = time.monotonic()
            return
        state.failures += 1
        if state.failures >= self.failure_threshold:
            state.status = "open"
            state.opened_at = time.monotonic()

    def status(self, name: str) -> str:
        return self._state(name).status

    def snapshot(self) -> dict[str, str]:
        return {name: state.status for name, state in self._states.items()}
