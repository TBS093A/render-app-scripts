"""Pure logic: what an attempt container is allowed to do, and the one place that turns it into ``docker run``.

``ContainerSpec`` is per attempt (what to run); ``RunPolicy`` is per node (how it is sandboxed), built
once at startup by ``build_policy`` from the configuration and facts about the host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from xgpu_agent.config import Config, ConfigError

AGENT_LABEL = "xgpu.agent"
AUTO = "auto"

# Image user of images/blender (and a safe default for others) when the agent itself runs as root.
DEFAULT_CONTAINER_USER = (10001, 10001)


class PolicyError(ConfigError):
    pass


@dataclass(frozen=True)
class ContainerSpec:
    name: str
    image: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    mounts: list[tuple[Path, str]] = field(default_factory=list)  # (host path, container path), read-write


@dataclass(frozen=True)
class RunPolicy:
    """Sandbox of every attempt container. Inputs and outputs are moved by the agent, so the container
    needs no network; it writes only to its mounts and to a tmpfs /tmp."""

    user: tuple[int, int] | None = DEFAULT_CONTAINER_USER  # uid, gid
    gpus: str | None = None  # value of --gpus; None: no GPU access
    cpus: float | None = None  # per container (slot)
    memory_mb: int | None = None  # per container (slot), swap included
    pids_limit: int | None = 4096
    network: str = "none"
    read_only: bool = True
    tmpfs: tuple[str, ...] = ("/tmp",)
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class HostFacts:
    cpus: int
    memory_mb: int
    gpu_count: int
    euid: int
    egid: int


def slot_limits(
    host_cpus: int, host_memory_mb: int, slots: int, *, reserve_cpus: float = 1.0, reserve_memory_mb: int = 1024
) -> tuple[float, int]:
    """Splits the host between ``slots`` containers, keeping a reserve for the OS, docker and the agent."""
    slots = max(1, slots)
    cpus = max(1.0, (host_cpus - (reserve_cpus if host_cpus > 2 else 0)) / slots)
    memory = max(512, (host_memory_mb - (reserve_memory_mb if host_memory_mb > 4 * reserve_memory_mb else 0)) // slots)
    return round(cpus, 2), int(memory)


def resolve_gpus(setting: str, gpu_count: int) -> str | None:
    """``auto``: all GPUs when the host has any, none otherwise (plain runc hosts reject --gpus)."""
    value = setting.strip().lower()
    if value == AUTO:
        return "all" if gpu_count > 0 else None
    if value in {"", "none", "0", "false", "off"}:
        return None
    return setting.strip()


def parse_user(value: str) -> tuple[int, int]:
    try:
        uid, _, gid = value.partition(":")
        return int(uid), int(gid or uid)
    except ValueError as exc:
        raise PolicyError(f"container user must be uid[:gid], got {value!r}") from exc


def resolve_user(setting: str, euid: int, egid: int) -> tuple[int, int]:
    """``auto``: the agent's own user, so attempt files stay its own; as root, the unprivileged image user.

    A non-root agent cannot hand its directories to another user, so it may only run containers as itself.
    """
    if setting.strip().lower() == AUTO:
        return (euid, egid) if euid != 0 else DEFAULT_CONTAINER_USER
    user = parse_user(setting)
    if user[0] == 0:
        raise PolicyError("containers must not run as root")
    if euid != 0 and user != (euid, egid):
        raise PolicyError(f"a non-root agent ({euid}:{egid}) can only run containers as itself, not {value_of(user)}")
    return user


def value_of(user: tuple[int, int]) -> str:
    return f"{user[0]}:{user[1]}"


def build_policy(config: Config, host: HostFacts) -> RunPolicy:
    default_cpus, default_memory = slot_limits(host.cpus, host.memory_mb, config.tasks_limit)
    return RunPolicy(
        user=resolve_user(config.container_user, host.euid, host.egid),
        gpus=resolve_gpus(config.gpus, host.gpu_count),
        cpus=config.slot_cpus or default_cpus,
        memory_mb=config.slot_memory_mb or default_memory,
        pids_limit=config.pids_limit,
        network=config.container_network,
        extra_args=config.docker_extra_args,
    )


def docker_run_args(spec: ContainerSpec, policy: RunPolicy, *, docker: str = "docker") -> list[str]:
    args = [docker, "run", "--rm", "--name", spec.name, "--label", f"{AGENT_LABEL}=1"]
    # sandbox
    args += ["--network", policy.network, "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
    if policy.user is not None:
        args += ["--user", value_of(policy.user)]
    if policy.read_only:
        args.append("--read-only")
    for path in policy.tmpfs:
        args += ["--tmpfs", path]
    # resources
    if policy.cpus:
        args += ["--cpus", f"{policy.cpus:g}"]
    if policy.memory_mb:
        args += ["--memory", f"{policy.memory_mb}m", "--memory-swap", f"{policy.memory_mb}m"]
    if policy.pids_limit:
        args += ["--pids-limit", str(policy.pids_limit)]
    if policy.gpus:
        args += ["--gpus", policy.gpus]
    # attempt
    for host, container in spec.mounts:
        args += ["-v", f"{host}:{container}:rw"]
    for key, value in sorted(spec.env.items()):
        args += ["-e", f"{key}={value}"]
    args += list(policy.extra_args)
    args.append(spec.image)
    args += spec.command
    return args
