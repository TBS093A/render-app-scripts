"""Pure logic: what an attempt container is allowed to do, and the one place that turns it into ``docker run``.

``ContainerSpec`` is per attempt (what to run, whether it needs a GPU, how many slots share the host);
``RunPolicy`` is per node (sandbox and host size), built once at startup by ``build_policy``. The
container's resources follow from both (``RunPolicy.resources``), so a change of ``tasks_limit`` in the
backend resizes the next containers without restarting the agent.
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


class ResourceError(RuntimeError):
    """The attempt needs something this node cannot give (e.g. a GPU on a node without GPU access)."""


@dataclass(frozen=True)
class ContainerSpec:
    name: str
    image: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    mounts: list[tuple[Path, str]] = field(default_factory=list)  # (host path, container path), read-write
    gpu: bool = False  # the task needs a GPU (assignment requirements)
    slots: int = 1  # attempt containers sharing the host (the server's tasks_limit)
    network: str | None = None  # instead of the policy's (a multi-node gang: the host network)
    shm_size: str | None = None  # /dev/shm size (NCCL between the GPUs of a gang rank)
    read_only: bool | None = None  # instead of the policy's (an internet attempt: a writable root)
    user: tuple[int, int] | None = None  # instead of the policy's (an internet attempt: its image's user)


@dataclass(frozen=True)
class Resources:
    cpus: float
    memory_mb: int  # swap included
    gpus: str | None  # value of --gpus; None: no GPU access


@dataclass(frozen=True)
class RunPolicy:
    """Sandbox of every attempt container. Inputs and outputs are moved by the agent, so the container
    needs no network; it writes only to its mounts and to a tmpfs /tmp."""

    host_cpus: int
    host_memory_mb: int
    user: tuple[int, int] | None = DEFAULT_CONTAINER_USER  # uid, gid
    gpus: str | None = None  # the node's GPU access as a --gpus value; None: no GPUs
    slot_cpus: float | None = None  # fixed per container instead of the host split between slots
    slot_memory_mb: int | None = None
    pids_limit: int | None = 4096
    network: str = "none"
    read_only: bool = True
    tmpfs: tuple[str, ...] = ("/tmp",)
    extra_args: tuple[str, ...] = ()

    def resources(self, *, slots: int, gpu: bool) -> Resources:
        if gpu and not self.gpus:
            raise ResourceError("the task needs a GPU, but this node has no GPU access (see XGPU_GPUS)")
        cpus, memory_mb = slot_limits(self.host_cpus, self.host_memory_mb, slots)
        return Resources(
            cpus=self.slot_cpus or cpus,
            memory_mb=self.slot_memory_mb or memory_mb,
            gpus=self.gpus if gpu else None,
        )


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
    return RunPolicy(
        host_cpus=host.cpus,
        host_memory_mb=host.memory_mb,
        user=resolve_user(config.container_user, host.euid, host.egid),
        gpus=resolve_gpus(config.gpus, host.gpu_count),
        slot_cpus=config.slot_cpus,
        slot_memory_mb=config.slot_memory_mb,
        pids_limit=config.pids_limit,
        network=config.container_network,
        extra_args=config.docker_extra_args,
    )


def docker_run_args(spec: ContainerSpec, policy: RunPolicy, *, docker: str = "docker") -> list[str]:
    resources = policy.resources(slots=spec.slots, gpu=spec.gpu)
    args = [docker, "run", "--rm", "--name", spec.name, "--label", f"{AGENT_LABEL}=1"]
    # sandbox
    network = spec.network or policy.network
    args += ["--network", network, "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
    user = spec.user or policy.user
    if user is not None:
        args += ["--user", value_of(user)]
    if policy.read_only if spec.read_only is None else spec.read_only:
        args.append("--read-only")
    for path in policy.tmpfs:
        args += ["--tmpfs", path]
    # resources
    args += ["--cpus", f"{resources.cpus:g}"]
    args += ["--memory", f"{resources.memory_mb}m", "--memory-swap", f"{resources.memory_mb}m"]
    if spec.shm_size:
        args += ["--shm-size", spec.shm_size]
    if policy.pids_limit:
        args += ["--pids-limit", str(policy.pids_limit)]
    if resources.gpus:
        args += ["--gpus", resources.gpus]
    # attempt
    for host, container in spec.mounts:
        args += ["-v", f"{host}:{container}:rw"]
    for key, value in sorted(spec.env.items()):
        args += ["-e", f"{key}={value}"]
    args += list(policy.extra_args)
    args.append(spec.image)
    args += spec.command
    return args
