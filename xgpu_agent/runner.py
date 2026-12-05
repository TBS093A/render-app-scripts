"""I/O: running attempt containers. ``ContainerRunner`` is the port; ``DockerRunner`` uses the docker CLI.

The command line itself (sandbox, limits, mounts) is built by ``container.docker_run_args``.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
from collections.abc import AsyncIterator
from typing import Protocol

from xgpu_agent.container import AGENT_LABEL, ContainerSpec, RunPolicy, docker_run_args

logger = logging.getLogger(__name__)


class ContainerHandle(Protocol):
    def lines(self) -> AsyncIterator[str]:
        """stdout and stderr lines, until the container exits."""

    async def wait(self) -> int:
        """Exit code."""

    async def stop(self) -> None:
        """Stop the container (idempotent); ``wait`` returns afterwards."""


class ContainerRunner(Protocol):
    @property
    def container_user(self) -> tuple[int, int] | None:
        """uid, gid the containers run as; the attempt directory is handed to it before the start."""

    async def start(self, spec: ContainerSpec) -> ContainerHandle: ...

    async def cleanup_orphans(self) -> None:
        """Remove containers left behind by a previous agent process."""


class DockerHandle:
    def __init__(self, process: asyncio.subprocess.Process, name: str, docker: str, stop_timeout: int) -> None:
        self._process = process
        self._name = name
        self._docker = docker
        self._stop_timeout = stop_timeout
        self._stopped = False

    async def lines(self) -> AsyncIterator[str]:
        assert self._process.stdout is not None
        while True:
            raw = await self._process.stdout.readline()
            if not raw:
                return
            yield raw.decode("utf-8", errors="replace").rstrip("\r\n")

    async def wait(self) -> int:
        return await self._process.wait()

    async def stop(self) -> None:
        if self._stopped or self._process.returncode is not None:
            return
        self._stopped = True
        stopper = await asyncio.create_subprocess_exec(
            self._docker, "stop", "-t", str(self._stop_timeout), self._name,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        await stopper.wait()
        if self._process.returncode is None:
            try:
                await asyncio.wait_for(self._process.wait(), timeout=self._stop_timeout + 5)
            except TimeoutError:
                self._process.kill()


class DockerRunner:
    def __init__(self, policy: RunPolicy, docker: str = "docker", stop_timeout: int = 10) -> None:
        self.policy = policy
        self.docker = docker
        self.stop_timeout = stop_timeout

    @property
    def container_user(self) -> tuple[int, int] | None:
        return self.policy.user

    async def start(self, spec: ContainerSpec) -> DockerHandle:
        args = docker_run_args(spec, self.policy, docker=self.docker)
        logger.info("starting container: %s", shlex.join(args))
        process = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, limit=1 << 20
        )
        return DockerHandle(process, spec.name, self.docker, self.stop_timeout)

    async def cleanup_orphans(self) -> None:
        lister = await asyncio.create_subprocess_exec(
            self.docker, "ps", "-aq", "--filter", f"label={AGENT_LABEL}=1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        out, _ = await lister.communicate()
        ids = out.decode().split()
        if ids:
            logger.warning("removing %d containers left by a previous agent run", len(ids))
            remover = await asyncio.create_subprocess_exec(
                self.docker, "rm", "-f", *ids, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            await remover.wait()
