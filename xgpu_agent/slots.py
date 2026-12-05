"""Pure logic: which attempts this node holds, which may run now (tasks_limit) and what to cancel."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from xgpu_agent.protocol import Assignment, HeartbeatResponse


@dataclass
class Decision:
    start: list[Assignment] = field(default_factory=list)  # run these now
    stop_running: list[int] = field(default_factory=list)  # tear these down (container / downloads)
    dropped_queued: list[int] = field(default_factory=list)  # cancelled before they started


class Slots:
    """Holds every attempt the backend gave this node until the agent releases it.

    Held attempts (queued and running) are all reported in ``running_attempt_ids``, so their leases are
    renewed and the backend does not deliver them again. At most ``limit`` run at the same time; the limit
    is the server's ``tasks_limit`` from the backend (1 until the backend has said otherwise). Lowering it
    never stops running attempts, it only holds back new ones.
    """

    def __init__(self, limit: int = 1) -> None:
        self.limit = max(1, int(limit))
        self._running: dict[int, Assignment] = {}
        self._queued: OrderedDict[int, Assignment] = OrderedDict()

    @property
    def running_ids(self) -> list[int]:
        return sorted(self._running)

    @property
    def queued_ids(self) -> list[int]:
        return list(self._queued)

    def held_ids(self) -> list[int]:
        return sorted([*self._running, *self._queued])

    def free(self) -> int:
        return self.limit - len(self._running)

    def resize(self, limit: int | None) -> list[Assignment]:
        """Applies the backend's tasks_limit; returns queued attempts that may start now."""
        if limit is not None:
            self.limit = max(1, int(limit))
        return self._fill()

    def on_heartbeat(self, response: HeartbeatResponse) -> Decision:
        decision = Decision()
        if response.tasks_limit is not None:
            self.limit = max(1, response.tasks_limit)
        for attempt_id in response.cancel:
            if attempt_id in self._running:
                decision.stop_running.append(attempt_id)  # released when its runner finishes
            elif self._queued.pop(attempt_id, None) is not None:
                decision.dropped_queued.append(attempt_id)
        cancelled = set(response.cancel)
        for assignment in response.assignments:
            attempt_id = assignment.attempt_id
            if attempt_id in cancelled or attempt_id in self._running or attempt_id in self._queued:
                continue
            self._queued[attempt_id] = assignment
        decision.start = self._fill()
        return decision

    def release(self, attempt_id: int) -> list[Assignment]:
        """An attempt finished (any outcome). Returns queued attempts that may start now."""
        self._running.pop(attempt_id, None)
        self._queued.pop(attempt_id, None)
        return self._fill()

    def _fill(self) -> list[Assignment]:
        started = []
        while self._queued and self.free() > 0:
            attempt_id, assignment = self._queued.popitem(last=False)
            self._running[attempt_id] = assignment
            started.append(assignment)
        return started
