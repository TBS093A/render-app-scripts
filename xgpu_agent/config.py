"""Agent configuration from environment variables (see README). Parsing only; ``auto`` values are
resolved against the host in ``container.build_policy``. How many attempts run in parallel is not
configured here: it is the server's ``tasks_limit`` in the backend."""

from __future__ import annotations

import os
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


class ConfigError(ValueError):
    pass


def _list(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _labels(value: str | None) -> dict[str, str]:
    labels = {}
    for item in _list(value):
        if "=" not in item:
            raise ConfigError(f"XGPU_LABELS entry {item!r} is not key=value")
        key, val = item.split("=", 1)
        labels[key.strip()] = val.strip()
    return labels


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _number(env: dict[str, str], name: str, parse: Callable[[str], T], default: T, minimum: T | None = None) -> T:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = parse(raw)
    except ValueError as exc:
        raise ConfigError(f"{name}: {raw!r} is not a number") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class Config:
    backend_url: str
    server_token: str
    capabilities: list[str] = field(default_factory=lambda: ["blender-render"])
    site: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    work_dir: Path = Path("/var/lib/xgpu-agent")
    log_flush_seconds: float = 1.0
    keep_work_dirs: bool = False
    # container sandbox (see container.RunPolicy)
    docker: str = "docker"
    gpus: str = "auto"  # auto | none | all | value of --gpus, e.g. "device=0"
    container_user: str = "auto"  # auto | uid[:gid]
    container_network: str = "none"
    slot_cpus: float | None = None  # default: host CPUs split between slots
    slot_memory_mb: int | None = None  # default: host RAM split between slots
    pids_limit: int = 4096
    docker_extra_args: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Config:
        env = dict(os.environ if env is None else env)
        backend_url = env.get("XGPU_BACKEND_URL", "").strip()
        token = env.get("XGPU_SERVER_TOKEN", "").strip()
        if not backend_url:
            raise ConfigError("XGPU_BACKEND_URL is required")
        if not token:
            raise ConfigError("XGPU_SERVER_TOKEN is required (the token returned by POST /servers)")
        return cls(
            backend_url=backend_url,
            server_token=token,
            capabilities=_list(env.get("XGPU_CAPABILITIES", "blender-render")),
            site=env.get("XGPU_SITE") or None,
            labels=_labels(env.get("XGPU_LABELS")),
            work_dir=Path(env.get("XGPU_WORK_DIR") or "/var/lib/xgpu-agent").expanduser(),
            log_flush_seconds=_number(env, "XGPU_LOG_FLUSH_SECONDS", float, 1.0, minimum=0.05),
            keep_work_dirs=_bool(env.get("XGPU_KEEP_WORK_DIRS"), False),
            docker=env.get("XGPU_DOCKER_BIN") or "docker",
            gpus=env.get("XGPU_GPUS", "").strip() or "auto",
            container_user=env.get("XGPU_CONTAINER_USER", "").strip() or "auto",
            container_network=env.get("XGPU_CONTAINER_NETWORK", "").strip() or "none",
            slot_cpus=_number(env, "XGPU_SLOT_CPUS", float, None, minimum=0.1),
            slot_memory_mb=_number(env, "XGPU_SLOT_MEMORY_MB", int, None, minimum=128),
            pids_limit=_number(env, "XGPU_PIDS_LIMIT", int, 4096, minimum=16),
            docker_extra_args=tuple(shlex.split(env.get("XGPU_DOCKER_EXTRA_ARGS", ""))),
        )
