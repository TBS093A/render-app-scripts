"""Agent configuration from environment variables (see README). Parsing only; ``auto`` values are
resolved against the host in ``container.build_policy``. How many attempts run in parallel is not
configured here: it is the server's ``tasks_limit`` in the backend."""

from __future__ import annotations

import os
import re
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


_ADDRESS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]{0,254}$")


def _address(value: str | None) -> str | None:
    value = (value or "").strip()
    if value and not _ADDRESS.match(value):
        raise ConfigError(f"XGPU_ADDRESS must be an IP address or a host name, got {value!r}")
    return value or None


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
    # where the other nodes of the site reach this one (overlay IP, e.g. WireGuard); without it the
    # node never joins a multi-node gang
    address: str | None = None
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
    # multi-node gangs (assignment network mode "site"): their container network and /dev/shm (NCCL)
    gang_network: str = "host"
    gang_shm_size: str = "1g"
    nccl_socket_ifname: str | None = None  # NIC of the site overlay for NCCL/gloo (e.g. wg0)
    # assignment network mode "internet" (ci-runner): refused unless the operator allows it
    allow_internet: bool = False
    internet_network: str = "bridge"
    internet_user: str = "1001:1001"  # uid of ghcr.io/actions/actions-runner (owns /home/runner)
    sync_seconds: float = 60.0  # how often outputs.sync_dirs are uploaded while a container runs
    sync_settle_seconds: float = 5.0  # a synced file is left alone this long after its last change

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
            address=_address(env.get("XGPU_ADDRESS")),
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
            gang_network=env.get("XGPU_GANG_NETWORK", "").strip() or "host",
            gang_shm_size=env.get("XGPU_GANG_SHM_SIZE", "").strip() or "1g",
            nccl_socket_ifname=env.get("XGPU_NCCL_SOCKET_IFNAME", "").strip() or None,
            allow_internet=_bool(env.get("XGPU_ALLOW_INTERNET"), False),
            internet_network=env.get("XGPU_INTERNET_NETWORK", "").strip() or "bridge",
            internet_user=env.get("XGPU_INTERNET_USER", "").strip() or "1001:1001",
            sync_seconds=_number(env, "XGPU_SYNC_SECONDS", float, 60.0, minimum=1.0),
            sync_settle_seconds=_number(env, "XGPU_SYNC_SETTLE_SECONDS", float, 5.0, minimum=0.0),
        )
