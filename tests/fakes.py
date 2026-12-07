"""Fakes for the agent's ports: container runner, file transfer and backend client."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from xgpu_agent.container import ContainerSpec
from xgpu_agent.protocol import (
    CONTAINER_WORK_ROOT,
    ClaimResponse,
    EventResponse,
    HeartbeatResponse,
    SelfResponse,
    UploadTarget,
)


@dataclass
class Script:
    """What a fake container does: print ``lines`` (one per ``delay`` s), write ``files``, exit with ``code``."""

    lines: list[str] = field(default_factory=list)
    code: int = 0
    delay: float = 0.0
    files: dict[str, bytes] = field(default_factory=dict)  # container path -> content
    hang: bool = False  # keep running after the lines until stopped
    early_files: dict[str, bytes] = field(default_factory=dict)  # written before the first line


class FakeHandle:
    def __init__(self, spec: ContainerSpec, script: Script) -> None:
        self.spec = spec
        self.script = script
        self.stopped = False
        self._done = asyncio.Event()
        self._stop = asyncio.Event()
        self._code: int | None = None

    def host(self, container_path: str) -> Path:
        for host, mount in self.spec.mounts:
            if container_path == mount or container_path.startswith(mount.rstrip("/") + "/"):
                return Path(host) / container_path[len(mount) :].lstrip("/")
        raise AssertionError(f"{container_path} is not mounted")

    async def lines(self) -> AsyncIterator[str]:
        self._write(self.script.early_files)
        try:
            for line in self.script.lines:
                if self._stop.is_set():
                    break
                if self.script.delay:
                    try:
                        await asyncio.wait_for(self._stop.wait(), self.script.delay)
                        break
                    except TimeoutError:
                        pass
                yield line
            if self.script.hang and not self._stop.is_set():
                await self._stop.wait()
            if not self._stop.is_set():
                self._write(self.script.files)
                self._code = self.script.code
            else:
                self._code = 137
        finally:
            self._done.set()

    def _write(self, files: dict[str, bytes]) -> None:
        for path, content in files.items():
            target = self.host(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

    async def wait(self) -> int:
        await self._done.wait()
        assert self._code is not None
        return self._code

    async def stop(self) -> None:
        self.stopped = True
        self._stop.set()


class FakeRunner:
    container_user = None  # the attempt directory stays the test's own

    def __init__(self, script: Script | Callable[[ContainerSpec], Script] | None = None) -> None:
        self.script = script or Script()
        self.handles: list[FakeHandle] = []
        self.cleaned = False

    async def start(self, spec: ContainerSpec) -> FakeHandle:
        script = self.script(spec) if callable(self.script) else self.script
        handle = FakeHandle(spec, script)
        self.handles.append(handle)
        return handle

    async def cleanup_orphans(self) -> None:
        self.cleaned = True


def blender_script(spec: ContainerSpec, delay: float = 0.0) -> Script:
    """Pretends to be ``blender ... -o /work/out/frame_#### -s S -e E -a``: prints Fra:N, writes PNGs."""
    command = spec.command
    start = int(command[command.index("-s") + 1])
    end = int(command[command.index("-e") + 1])
    output = command[command.index("-o") + 1]
    lines, files = [], {}
    for frame in range(start, end + 1):
        lines += [f"Fra:{frame} Mem:12.00M | Rendering 1 / 64 samples", f"Saved: frame {frame}"]
        hashes = re.search(r"#+", output).group(0)
        files[output.replace(hashes, str(frame).zfill(len(hashes))) + ".png"] = f"png {frame}".encode()
    assert output.startswith(CONTAINER_WORK_ROOT + "/")
    return Script(lines=lines, files=files, delay=delay)


class FakeTransfer:
    def __init__(self, content: bytes = b"blend", fail_download: bool = False, block: bool = False) -> None:
        self.content = content
        self.fail_download = fail_download
        self.block = block
        self.downloads: list[tuple[str, Path]] = []
        self.uploads: list[tuple[str, str, bytes, dict]] = []  # (url, key, content, fields)
        self.puts: list[tuple[str, str]] = []  # (url, text): full logs

    async def download(self, url: str, dest: Path) -> None:
        self.downloads.append((url, dest))
        if self.block:
            await asyncio.Event().wait()
        if self.fail_download:
            raise RuntimeError("download failed: 403")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.content)

    async def upload(self, target: UploadTarget, key: str, source: Path) -> None:
        self.uploads.append((target.url, key, source.read_bytes(), dict(target.fields)))

    async def put(self, url: str, source: Path) -> None:
        self.puts.append((url, source.read_text()))


class FakeClient:
    """Records events; ``stop_after`` makes the n-th event (1-based) answer stop=True."""

    def __init__(self, stop_after: int | None = None, tasks_limit: int = 1) -> None:
        self.events: list[tuple[int, dict]] = []
        self.heartbeats: list[list[int]] = []
        self.responses: list[HeartbeatResponse] = []
        self.self_payloads: list[dict] = []
        self.stop_after = stop_after
        self.tasks_limit = tasks_limit  # the server's tasks_limit in the "backend"
        self.queued: list[dict] = []  # requests of an endpoint replica, handed out by claim_requests
        self.answers: list[dict] = []

    async def update_self(self, payload: dict) -> SelfResponse:
        self.self_payloads.append(payload)
        return SelfResponse(
            server_id=1, capabilities=payload["capabilities"], site=payload["site"], tasks_limit=self.tasks_limit
        )

    async def heartbeat(self, running, metrics) -> HeartbeatResponse:
        self.heartbeats.append(list(running))
        if self.responses:
            return replace(self.responses.pop(0), tasks_limit=self.tasks_limit)
        return HeartbeatResponse(
            assignments=[], cancel=[], heartbeat_interval_seconds=0.05, tasks_limit=self.tasks_limit
        )

    async def send_event(self, attempt_id: int, body: dict) -> EventResponse:
        self.events.append((attempt_id, body))
        stop = self.stop_after is not None and len(self.events) >= self.stop_after
        return EventResponse(accepted=not stop, stop=stop, status=None)

    def statuses(self, attempt_id: int) -> list[str]:
        return [b["status"] for i, b in self.events if i == attempt_id and "status" in b]

    async def claim_requests(self, attempt_id: int, limit: int, wait_seconds: float) -> ClaimResponse:
        taken, self.queued = self.queued[:limit], self.queued[limit:]
        if not taken:
            await asyncio.sleep(0.01)
        return ClaimResponse(requests=taken, stop=False)

    async def send_answers(self, attempt_id: int, answers: list[dict]) -> list[str]:
        self.answers.extend(answers)
        return [a["id"] for a in answers]
