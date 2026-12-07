"""Agent protocol v1 — the only module that knows the wire format of the backend.

Mirrors ``application_v2/xgpu/agent/api.py`` (render-app-backend):

    PUT  /agent/v1/self                     resources, capabilities, site, labels
    POST /agent/v1/heartbeat                renews leases; returns new assignments and attempts to stop
    POST /agent/v1/attempts/{id}/events     status / progress / log lines of one attempt

Auth: ``Authorization: Bearer <server token>`` (the token returned by ``POST /servers``).

Nodes pull work, so they work behind NAT. An attempt the agent holds (queued or running) is listed in
``running_attempt_ids`` of every heartbeat: that renews its lease and stops the backend from handing it
out again. Ids in ``cancel`` must be stopped (cancelled, lost, reassigned or unknown to the backend).

When the agent is rewritten in Go or Rust, this file is the spec to port.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

API_PREFIX = "/agent/v1"

# Container-side root shared with the host: every input path and ``outputs.local_dir`` live under it.
# This is a convention of the workloads (blender-render uses /work/in and /work/out), not a protocol field.
CONTAINER_WORK_ROOT = "/work"

# Limits enforced by the backend schema (AttemptEventSchema).
MAX_LOG_LINES_PER_EVENT = 1000
MAX_ERROR_CHARS = 10_000


class AttemptStatus:
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


# --- messages ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class InputFile:
    url: str  # presigned GET
    path: str  # absolute path inside the container


@dataclass(frozen=True)
class UploadTarget:
    """Presigned POST policy: multipart form with ``fields`` plus ``key`` and ``file``."""

    url: str
    fields: dict[str, str]


@dataclass(frozen=True)
class Outputs:
    local_dir: str | None = None  # container path whose files are uploaded after success
    prefix: str = ""  # object key prefix; key = prefix + file path relative to local_dir
    upload: UploadTarget | None = None
    # sub-directories of local_dir uploaded while the container runs (e.g. training checkpoints)
    sync_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProgressSpec:
    """How to turn log lines into progress 0..1.

    kind="frame": group 1 of ``pattern`` is a frame number in [frame_start, frame_end];
    kind="fraction": group 1 is already 0..1; kind="percent": group 1 is 0..100.
    """

    pattern: str
    kind: str = "frame"
    frame_start: int | None = None
    frame_end: int | None = None


@dataclass(frozen=True)
class Requirements:
    """What the task needs from the node; the scheduler already matched them, the agent sizes the
    container by them (no GPU access for a CPU task)."""

    gpu: bool = True
    min_gpu_memory_mb: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Requirements:
        data = data or {}
        return cls(gpu=bool(data.get("gpu", True)), min_gpu_memory_mb=int(data.get("min_gpu_memory_mb") or 0))


@dataclass(frozen=True)
class NetworkSpec:
    """Network of an attempt that leaves the sandbox. ``mode`` "site": a multi-node gang (e.g.
    pytorch-ddp) whose ranks reach each other over the site overlay, so the container runs on the
    agent's gang network (the host's). "internet": outbound access (ci-runner), if the node allows it."""

    mode: str
    ports: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> NetworkSpec | None:
        if not data or not data.get("mode"):
            return None
        return cls(mode=str(data["mode"]), ports=tuple(int(p) for p in data.get("ports") or ()))


@dataclass(frozen=True)
class RelaySpec:
    """An inference endpoint replica: the agent writes each claimed request into ``requests`` as
    <id>.json and sends back the <id>.json answers the container writes into ``responses``."""

    requests: str
    responses: str

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RelaySpec | None:
        if not data or not data.get("requests") or not data.get("responses"):
            return None
        return cls(requests=str(data["requests"]), responses=str(data["responses"]))


def _tasks_limit(data: dict[str, Any]) -> int | None:
    value = data.get("tasks_limit")
    return max(1, int(value)) if value is not None else None


@dataclass(frozen=True)
class Assignment:
    attempt_id: int
    job_id: str
    task_id: int
    workload_type: str
    image: str
    command: list[str]
    rank: int = 0
    group_size: int = 1
    lease_seconds: int = 60
    requirements: Requirements = field(default_factory=Requirements)
    env: dict[str, str] = field(default_factory=dict)
    inputs: list[InputFile] = field(default_factory=list)
    outputs: Outputs = field(default_factory=Outputs)
    progress: ProgressSpec | None = None
    log_upload: str | None = None  # presigned PUT for the full container log
    network: NetworkSpec | None = None  # None: the sandbox without network
    relay: RelaySpec | None = None  # None: not an endpoint replica

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Assignment:
        outputs = data.get("outputs") or {}
        log_upload = (data.get("log") or {}).get("upload")
        upload = outputs.get("upload")
        progress = data.get("progress")
        return cls(
            attempt_id=int(data["attempt_id"]),
            job_id=str(data["job_id"]),
            task_id=int(data["task_id"]),
            workload_type=str(data.get("workload_type", "")),
            image=str(data["image"]),
            command=[str(c) for c in data.get("command") or []],
            rank=int(data.get("rank") or 0),
            group_size=int(data.get("group_size") or 1),
            lease_seconds=int(data.get("lease_seconds") or 60),
            requirements=Requirements.from_dict(data.get("requirements")),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            inputs=[InputFile(url=str(i["url"]), path=str(i["path"])) for i in data.get("inputs") or []],
            outputs=Outputs(
                local_dir=outputs.get("local_dir"),
                prefix=str(outputs.get("prefix") or ""),
                sync_dirs=tuple(str(d) for d in outputs.get("sync_dirs") or ()),
                upload=UploadTarget(url=str(upload["url"]), fields=dict(upload.get("fields") or {}))
                if upload
                else None,
            ),
            progress=ProgressSpec(
                pattern=str(progress["pattern"]),
                kind=str(progress.get("kind") or "frame"),
                frame_start=progress.get("frame_start"),
                frame_end=progress.get("frame_end"),
            )
            if progress and progress.get("pattern")
            else None,
            log_upload=str(log_upload) if log_upload else None,
            network=NetworkSpec.from_dict(data.get("network")),
            relay=RelaySpec.from_dict(data.get("relay")),
        )


@dataclass(frozen=True)
class HeartbeatResponse:
    assignments: list[Assignment]
    cancel: list[int]
    heartbeat_interval_seconds: float
    tasks_limit: int | None = None  # parallel attempts the owner allows (PUT /servers/{id}); can change

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeartbeatResponse:
        return cls(
            assignments=[Assignment.from_dict(a) for a in data.get("assignments") or []],
            cancel=[int(i) for i in data.get("cancel") or []],
            heartbeat_interval_seconds=float(data.get("heartbeat_interval_seconds") or 15),
            tasks_limit=_tasks_limit(data),
        )


@dataclass(frozen=True)
class SelfResponse:
    server_id: int
    capabilities: list[str]
    site: str | None
    tasks_limit: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelfResponse:
        return cls(
            server_id=int(data["server_id"]),
            capabilities=list(data.get("capabilities") or []),
            site=data.get("site"),
            tasks_limit=_tasks_limit(data),
        )


@dataclass(frozen=True)
class EventResponse:
    accepted: bool
    stop: bool
    status: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EventResponse:
        return cls(accepted=bool(data.get("accepted")), stop=bool(data.get("stop")), status=data.get("status"))


@dataclass(frozen=True)
class ClaimResponse:
    requests: list[dict[str, Any]]  # [{"id", "input"}]
    stop: bool  # the attempt ended: no more requests come

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaimResponse:
        return cls(requests=list(data.get("requests") or []), stop=bool(data.get("stop")))


def self_payload(
    *,
    gpu: list[dict[str, Any]] | None,
    cpu: dict[str, Any] | None,
    ram: str | None,
    capabilities: list[str],
    site: str | None,
    labels: dict[str, str] | None,
    address: str | None = None,
) -> dict[str, Any]:
    """Body of PUT /self. GPU entries need ``memory`` in MiB: the scheduler filters on it."""
    return {
        "gpu": gpu,
        "cpu": cpu,
        "ram": ram,
        "capabilities": capabilities,
        "site": site,
        "labels": labels,
        "address": address,
    }


def heartbeat_payload(running_attempt_ids: list[int], metrics: dict[str, Any] | None) -> dict[str, Any]:
    return {"running_attempt_ids": sorted(running_attempt_ids), "metrics": metrics}


def event_payload(
    *,
    status: str | None = None,
    progress: float | None = None,
    log_lines: list[str] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if status is not None:
        body["status"] = status
    if progress is not None:
        body["progress"] = max(0.0, min(1.0, float(progress)))
    if log_lines:
        body["log_lines"] = list(log_lines)[-MAX_LOG_LINES_PER_EVENT:]
    if error is not None:
        body["error"] = error[-MAX_ERROR_CHARS:]
    return body


# --- HTTP client ---------------------------------------------------------------------------------


class ProtocolError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthError(ProtocolError):
    """401: the server token is wrong or the server was deleted. Retrying will not help."""


class AgentClient:
    def __init__(self, base_url: str, token: str, *, timeout: float = 30.0, transport=None) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + API_PREFIX,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = await self._http.request(method, path, json=body)
        if response.status_code == 401:
            raise AuthError("server token rejected (401)", 401)
        if response.status_code >= 400:
            raise ProtocolError(
                f"{method} {path} -> {response.status_code}: {response.text[:500]}", response.status_code
            )
        return response.json()

    async def update_self(self, payload: dict[str, Any]) -> SelfResponse:
        return SelfResponse.from_dict(await self._call("PUT", "/self", payload))

    async def heartbeat(self, running_attempt_ids: list[int], metrics: dict[str, Any] | None) -> HeartbeatResponse:
        data = await self._call("POST", "/heartbeat", heartbeat_payload(running_attempt_ids, metrics))
        return HeartbeatResponse.from_dict(data)

    async def send_event(self, attempt_id: int, body: dict[str, Any]) -> EventResponse:
        """404 (not our attempt any more) and 409 (illegal transition) both mean: stop working on it."""
        try:
            data = await self._call("POST", f"/attempts/{attempt_id}/events", body)
        except ProtocolError as exc:
            if exc.status_code in (404, 409):
                return EventResponse(accepted=False, stop=True, status=None)
            raise
        return EventResponse.from_dict(data)

    async def claim_requests(self, attempt_id: int, limit: int, wait_seconds: float) -> ClaimResponse:
        """Long poll for the requests of an endpoint replica (answers within ``wait_seconds``)."""
        body = {"limit": limit, "wait_seconds": wait_seconds}
        return ClaimResponse.from_dict(await self._call("POST", f"/attempts/{attempt_id}/requests", body))

    async def send_answers(self, attempt_id: int, answers: list[dict[str, Any]]) -> list[str]:
        data = await self._call("POST", f"/attempts/{attempt_id}/responses", {"answers": answers})
        return list(data.get("accepted") or [])
