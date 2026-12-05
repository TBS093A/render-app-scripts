"""DockerRunner and the sandbox against a real docker daemon (no GPU needed). Skipped without docker."""

import asyncio
import os
import shutil
import subprocess
import uuid

import pytest

from xgpu_agent.container import ContainerSpec, RunPolicy
from xgpu_agent.runner import DockerRunner

pytestmark = pytest.mark.integration

IMAGE = "busybox:1.36"
POLICY = RunPolicy(host_cpus=1, host_memory_mb=256, slot_cpus=1, slot_memory_mb=256, user=(os.geteuid(), os.getegid()))


@pytest.fixture(scope="module")
def docker():
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker is not available")
    subprocess.run(["docker", "pull", "-q", IMAGE], capture_output=True)


def run(spec: ContainerSpec) -> tuple[list[str], int]:
    async def scenario():
        handle = await DockerRunner(POLICY).start(spec)
        lines = [line async for line in handle.lines()]
        return lines, await handle.wait()

    return asyncio.run(scenario())


def name() -> str:
    return f"xgpu-it-{uuid.uuid4().hex[:8]}"


def test_runs_container_with_mount_and_streams_lines(docker, tmp_path):
    work = tmp_path / "work"
    (work / "in").mkdir(parents=True)
    (work / "in" / "scene.blend").write_text("hello")
    script = (
        "for i in 1 2 3; do echo Fra:$i; done; cat /work/in/scene.blend >&2; mkdir -p /work/out; "
        "echo png > /work/out/frame_0001.png; exit 3"
    )
    lines, code = run(ContainerSpec(name=name(), image=IMAGE, command=["sh", "-c", script], mounts=[(work, "/work")]))
    assert lines[-4:] == ["Fra:1", "Fra:2", "Fra:3", "hello"]  # docker may print a swap-limit warning first
    assert code == 3
    assert (work / "out" / "frame_0001.png").read_text() == "png\n"


def test_sandbox_is_enforced(docker, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    script = (
        "echo uid=$(id -u); "
        "touch /etc/x 2>/dev/null && echo rootfs=rw || echo rootfs=ro; "
        "touch /tmp/x && echo tmp=rw; "
        "touch /work/x && echo work=rw; "
        "wget -q -T 2 -O- http://1.1.1.1 >/dev/null 2>&1 && echo net=yes || echo net=no; "
        "cat /sys/fs/cgroup/memory.max 2>/dev/null || true"
    )
    lines, code = run(ContainerSpec(name=name(), image=IMAGE, command=["sh", "-c", script], mounts=[(work, "/work")]))
    assert code == 0, lines
    assert f"uid={os.geteuid()}" in lines
    assert {"rootfs=ro", "tmp=rw", "work=rw", "net=no"} <= set(lines)
    if any(line.isdigit() for line in lines):  # cgroup v2
        assert str(256 * 1024 * 1024) in lines


def test_stop_ends_a_running_container(docker):
    spec = ContainerSpec(name=name(), image=IMAGE, command=["sleep", "300"])

    async def scenario():
        handle = await DockerRunner(POLICY, stop_timeout=1).start(spec)
        await asyncio.sleep(1.5)
        await handle.stop()
        return await asyncio.wait_for(handle.wait(), 15)

    assert asyncio.run(scenario()) != 0
    names = subprocess.run(["docker", "ps", "-aq", "--filter", f"name={spec.name}"], capture_output=True, text=True)
    assert names.stdout.strip() == ""
