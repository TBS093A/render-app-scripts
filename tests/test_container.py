"""Container policy: slot limits, GPU and user resolution, and the docker command line."""

from dataclasses import replace
from pathlib import Path

import pytest

from xgpu_agent.config import Config, ConfigError
from xgpu_agent.container import (
    ContainerSpec,
    HostFacts,
    PolicyError,
    RunPolicy,
    build_policy,
    docker_run_args,
    resolve_gpus,
    resolve_user,
    slot_limits,
)

CONFIG = Config(backend_url="http://b", server_token="t")
GPU_HOST = HostFacts(cpus=16, memory_mb=65536, gpu_count=2, euid=1000, egid=1000)
CPU_HOST = HostFacts(cpus=4, memory_mb=8192, gpu_count=0, euid=0, egid=0)


def test_slot_limits_split_the_host_minus_a_reserve():
    assert slot_limits(16, 65536, 1) == (15.0, 64512)
    assert slot_limits(16, 65536, 3) == (5.0, 21504)
    assert slot_limits(2, 2048, 1) == (2.0, 2048)  # small hosts keep no reserve
    assert slot_limits(4, 4096, 16) == (1.0, 512)  # floors


@pytest.mark.parametrize(
    ("setting", "gpus", "expected"),
    [("auto", 2, "all"), ("auto", 0, None), ("none", 2, None), ("all", 0, "all"), ("device=0", 2, "device=0")],
)
def test_resolve_gpus(setting, gpus, expected):
    assert resolve_gpus(setting, gpus) == expected


def test_resolve_user():
    assert resolve_user("auto", 1000, 1001) == (1000, 1001)  # non-root agent: itself
    assert resolve_user("auto", 0, 0) == (10001, 10001)  # root agent: unprivileged image user
    assert resolve_user("2000:3000", 0, 0) == (2000, 3000)
    assert resolve_user("1000", 1000, 1000) == (1000, 1000)
    with pytest.raises(PolicyError):
        resolve_user("0:0", 0, 0)
    with pytest.raises(PolicyError):
        resolve_user("2000", 1000, 1000)  # cannot hand files to another user without root
    with pytest.raises(ConfigError):
        resolve_user("nobody", 0, 0)


def test_build_policy_from_config_and_host():
    gpu = build_policy(replace(CONFIG, tasks_limit=3), GPU_HOST)
    assert gpu == RunPolicy(user=(1000, 1000), gpus="all", cpus=5.0, memory_mb=21504)
    cpu = build_policy(
        replace(CONFIG, slot_cpus=1.5, slot_memory_mb=1024, docker_extra_args=("--shm-size", "1g")), CPU_HOST
    )
    assert (cpu.user, cpu.gpus, cpu.cpus, cpu.memory_mb) == ((10001, 10001), None, 1.5, 1024)
    assert cpu.network == "none" and cpu.read_only and cpu.extra_args == ("--shm-size", "1g")


def test_docker_run_args_sandbox_limits_and_attempt():
    spec = ContainerSpec(
        name="xgpu-attempt-1",
        image="xgpu-blender:4.2.23",
        command=["blender", "-b"],
        env={"B": "2", "A": "1"},
        mounts=[(Path("/var/lib/xgpu-agent/attempt-1/work"), "/work")],
    )
    policy = RunPolicy(user=(10001, 10001), gpus="all", cpus=2.5, memory_mb=4096, extra_args=("--shm-size", "1g"))
    assert docker_run_args(spec, policy) == [
        "docker", "run", "--rm", "--name", "xgpu-attempt-1", "--label", "xgpu.agent=1",
        "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "10001:10001", "--read-only", "--tmpfs", "/tmp",
        "--cpus", "2.5", "--memory", "4096m", "--memory-swap", "4096m", "--pids-limit", "4096",
        "--gpus", "all",
        "-v", "/var/lib/xgpu-agent/attempt-1/work:/work:rw", "-e", "A=1", "-e", "B=2",
        "--shm-size", "1g",
        "xgpu-blender:4.2.23", "blender", "-b",
    ]  # fmt: skip


def test_cpu_only_node_gets_no_gpus_flag():
    args = docker_run_args(ContainerSpec(name="n", image="i", command=[]), build_policy(CONFIG, CPU_HOST))
    assert "--gpus" not in args
    assert args[args.index("--user") + 1] == "10001:10001"
