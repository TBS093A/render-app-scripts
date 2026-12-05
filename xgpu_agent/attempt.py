"""Pure logic of one attempt: state machine and host/container path mapping. No I/O."""

from __future__ import annotations

import enum
import posixpath
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from xgpu_agent.protocol import CONTAINER_WORK_ROOT, Assignment, AttemptStatus


class Phase(enum.StrEnum):
    QUEUED = "QUEUED"  # accepted, waiting for a free slot
    STARTING = "STARTING"  # RUNNING reported, downloading inputs
    RUNNING = "RUNNING"  # container is running
    UPLOADING = "UPLOADING"  # container exited 0, uploading outputs
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"  # cancelled by the backend (heartbeat cancel or event stop): no final report


TERMINAL = frozenset({Phase.SUCCEEDED, Phase.FAILED, Phase.STOPPED})

TRANSITIONS: dict[Phase, frozenset[Phase]] = {
    Phase.QUEUED: frozenset({Phase.STARTING, Phase.STOPPED, Phase.FAILED}),
    Phase.STARTING: frozenset({Phase.RUNNING, Phase.STOPPED, Phase.FAILED}),
    Phase.RUNNING: frozenset({Phase.UPLOADING, Phase.STOPPED, Phase.FAILED}),
    Phase.UPLOADING: frozenset({Phase.SUCCEEDED, Phase.STOPPED, Phase.FAILED}),
    Phase.SUCCEEDED: frozenset(),
    Phase.FAILED: frozenset(),
    Phase.STOPPED: frozenset(),
}


class InvalidTransition(Exception):
    pass


class PathError(ValueError):
    pass


@dataclass
class AttemptState:
    attempt_id: int
    phase: Phase = Phase.QUEUED
    error: str | None = None
    stop_reason: str | None = None
    tail: deque[str] = field(default_factory=lambda: deque(maxlen=40))  # last log lines, for error reports

    @property
    def terminal(self) -> bool:
        return self.phase in TERMINAL

    @property
    def stop_requested(self) -> bool:
        return self.phase == Phase.STOPPED

    def to(self, phase: Phase) -> None:
        if phase not in TRANSITIONS[self.phase]:
            raise InvalidTransition(f"attempt {self.attempt_id}: {self.phase.value} -> {phase.value}")
        self.phase = phase

    def stop(self, reason: str) -> bool:
        """Backend says stop. Returns True when something was in flight and must be torn down."""
        if self.terminal:
            return False
        self.stop_reason = reason
        self.phase = Phase.STOPPED
        return True

    def fail(self, error: str) -> bool:
        """Returns False when the attempt already ended (e.g. stopped): then nothing is reported."""
        if self.terminal:
            return False
        self.error = error
        self.phase = Phase.FAILED
        return True

    def remember(self, line: str) -> None:
        self.tail.append(line)

    def final_event(self) -> dict | None:
        """The last event to send, or None when the backend must not hear from us (stopped)."""
        if self.phase == Phase.SUCCEEDED:
            return {"status": AttemptStatus.SUCCEEDED, "progress": 1.0}
        if self.phase == Phase.FAILED:
            error = self.error or "failed on node"
            if self.tail:
                error += "\n--- last log lines ---\n" + "\n".join(self.tail)
            return {"status": AttemptStatus.FAILED, "error": error}
        return None


def exit_error(code: int) -> str:
    if code == 137:
        return "container killed (exit code 137, out of memory or stopped)"
    return f"container exited with code {code}"


# --- paths -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptPaths:
    root: Path  # <work_dir>/attempt-<id>
    work: Path  # host dir mounted at CONTAINER_WORK_ROOT
    inputs: list[tuple[str, Path]]  # (url, host file)
    output_dir: Path | None

    @property
    def log(self) -> Path:
        """Full container output; outside ``work``, so the container cannot replace it."""
        return self.root / "attempt.log"

    @property
    def mounts(self) -> list[tuple[Path, str]]:
        return [(self.work, CONTAINER_WORK_ROOT)]


def to_host(container_path: str, work: Path) -> Path:
    """Maps a container path under /work to the host directory; rejects anything outside it."""
    normalized = posixpath.normpath(container_path)
    if not posixpath.isabs(normalized):
        raise PathError(f"path must be absolute: {container_path!r}")
    relative = posixpath.relpath(normalized, CONTAINER_WORK_ROOT)
    if relative == ".":
        return work
    if relative.startswith(".."):
        raise PathError(f"path {container_path!r} is outside {CONTAINER_WORK_ROOT}")
    return work.joinpath(*relative.split("/"))


def plan_paths(assignment: Assignment, work_dir: Path) -> AttemptPaths:
    root = work_dir / f"attempt-{assignment.attempt_id}"
    work = root / "work"
    inputs = [(i.url, to_host(i.path, work)) for i in assignment.inputs]
    local_dir = assignment.outputs.local_dir
    return AttemptPaths(root=root, work=work, inputs=inputs, output_dir=to_host(local_dir, work) if local_dir else None)
