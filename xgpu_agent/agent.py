"""Orchestration: heartbeat loop and execution of attempts. Talks to the world only through the ports
(AgentClient, ContainerRunner, Transfer), so tests swap them for fakes."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TextIO

import httpx

from xgpu_agent import sysinfo, workspace
from xgpu_agent.attempt import AttemptState, Phase, exit_error, plan_paths, to_host
from xgpu_agent.config import Config
from xgpu_agent.container import ContainerSpec, parse_user
from xgpu_agent.progress import LogBatcher, ProgressParser
from xgpu_agent.relay import Relay
from xgpu_agent.protocol import (
    AgentClient,
    Assignment,
    AttemptStatus,
    AuthError,
    EventResponse,
    ProtocolError,
    SelfResponse,
    event_payload,
    self_payload,
)
from xgpu_agent.runner import ContainerHandle, ContainerRunner
from xgpu_agent.slots import Slots
from xgpu_agent.transfer import Transfer

logger = logging.getLogger(__name__)

RETRYABLE = (httpx.TransportError, ProtocolError)


class _Stopped(Exception):
    pass


async def send_with_retry(
    client: AgentClient, attempt_id: int, body: dict, *, tries: int, base_delay: float = 1.0
) -> EventResponse:
    for attempt in range(1, tries + 1):
        try:
            return await client.send_event(attempt_id, body)
        except AuthError:
            raise
        except RETRYABLE as exc:
            if attempt == tries:
                raise
            delay = min(30.0, base_delay * 2 ** (attempt - 1))
            logger.warning("event for attempt %s failed (%s), retrying in %.0fs", attempt_id, exc, delay)
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


class AttemptExecution:
    """Runs one attempt: RUNNING -> download inputs -> container (logs/progress) -> upload -> final status."""

    def __init__(
        self,
        assignment: Assignment,
        *,
        config: Config,
        client: AgentClient,
        runner: ContainerRunner,
        transfer: Transfer,
        clock: Callable[[], float] = time.monotonic,
        slots: int = 1,
        final_event_tries: int = 8,
    ) -> None:
        self.assignment = assignment
        self.config = config
        self.client = client
        self.runner = runner
        self.transfer = transfer
        self.clock = clock
        self.slots = slots  # how many attempt containers share the host when this one starts
        self.final_event_tries = final_event_tries
        self.state = AttemptState(assignment.attempt_id)
        self.parser = ProgressParser(assignment.progress)
        self.batcher = LogBatcher(interval=config.log_flush_seconds)
        self._handle: ContainerHandle | None = None
        self._log: TextIO | None = None  # full container output, next to (not inside) the container's mount
        self._stop = asyncio.Event()
        self._output_dir: Path | None = None
        self._relay: Relay | None = None  # an inference endpoint replica: its requests and answers
        self._uploaded: dict[str, workspace.Stamp] = {}  # outputs already uploaded (synced while running)
        self._synced_at = clock()

    @property
    def attempt_id(self) -> int:
        return self.assignment.attempt_id

    async def stop(self, reason: str) -> None:
        """Called when the backend cancels the attempt (heartbeat ``cancel`` or event ``stop``)."""
        if not self.state.stop(reason):
            return
        logger.info("attempt %s: stopping (%s)", self.attempt_id, reason)
        self._stop.set()
        if self._handle is not None:
            await self._handle.stop()

    async def fail_and_stop(self, reason: str) -> None:
        """Agent shutdown: tear down and report FAILED so the task is retried without waiting for the lease."""
        if self.state.fail(reason):
            self._stop.set()
            if self._handle is not None:
                await self._handle.stop()

    async def run(self) -> Phase:
        paths = None
        try:
            paths = plan_paths(self.assignment, self.config.work_dir)
            await self._run(paths)
        except _Stopped:
            pass
        except AuthError:
            raise
        except Exception as exc:  # anything unexpected fails the attempt, never the agent
            if self.state.terminal:  # stopped or shut down meanwhile; the error is a consequence
                logger.debug("attempt %s: %s after %s", self.attempt_id, exc, self.state.phase.value)
            else:
                logger.exception("attempt %s failed", self.attempt_id)
                self.state.fail(f"{type(exc).__name__}: {exc}")
        finally:
            if self._handle is not None and not self.state.terminal:
                await self._handle.stop()
            if self._log is not None:
                self._log.close()
        if paths is not None:
            await self._upload_log(paths.log)  # before the final status, so a finished attempt has its log
        await self._report_final()
        if paths is not None and not self.config.keep_work_dirs:
            workspace.remove(paths)
        return self.state.phase

    # --- steps -------------------------------------------------------------------------------

    async def _run(self, paths) -> None:
        a = self.assignment
        self.state.to(Phase.STARTING)
        response = await send_with_retry(
            self.client, a.attempt_id, event_payload(status=AttemptStatus.RUNNING), tries=3
        )
        if response.stop:
            self.state.stop("backend refused RUNNING")
            raise _Stopped

        self._output_dir = paths.output_dir
        workspace.prepare(paths)
        if a.relay is not None:
            self._relay = Relay(self.client, a.attempt_id, to_host(a.relay.requests, paths.work), to_host(a.relay.responses, paths.work))
            self._relay.prepare()
        for url, dest in paths.inputs:
            await self._unless_stopped(self.transfer.download(url, dest))
        workspace.hand_over(paths, self.runner.container_user)

        env = {
            **a.env,
            "XGPU_ATTEMPT_ID": str(a.attempt_id),
            "XGPU_JOB_ID": a.job_id,
            "XGPU_RANK": str(a.rank),
            "XGPU_GROUP_SIZE": str(a.group_size),
            **self._gang_env(),
        }
        spec = ContainerSpec(
            name=f"xgpu-attempt-{a.attempt_id}",
            image=a.image,
            command=a.command,
            env=env,
            mounts=paths.mounts,
            gpu=a.requirements.gpu,
            slots=self.slots,
            **self._network(),
        )
        self._raise_if_stopped()
        self._log = paths.log.open("w", encoding="utf-8")
        self._handle = await self.runner.start(spec)
        if self._stop.is_set():
            await self._handle.stop()
            raise _Stopped
        self.state.to(Phase.RUNNING)

        code = await self._follow(self._handle)
        self._raise_if_stopped()
        await self._flush(final=True)
        self._raise_if_stopped()
        if code != 0:
            self.state.fail(exit_error(code))
            return

        self.state.to(Phase.UPLOADING)
        if paths.output_dir is not None:
            # what a sync already uploaded unchanged is not sent again
            files = [
                (path, name)
                for path, name in workspace.output_files(paths.output_dir)
                if self._uploaded.get(name) != workspace.stamp(path)
            ]
            if files and a.outputs.upload is None:
                raise RuntimeError("container produced outputs but the assignment has no upload target")
            for path, name in files:
                await self._unless_stopped(self.transfer.upload(a.outputs.upload, a.outputs.prefix + name, path))
            logger.info("attempt %s: uploaded %d files", a.attempt_id, len(files))
        self.state.to(Phase.SUCCEEDED)

    def _network(self) -> dict[str, Any]:
        """Container network of the attempt: the sandbox's, or the gang network for a multi-node gang."""
        network = self.assignment.network
        if network is None:
            return {}
        if network.mode == "internet":
            return self._internet()
        if network.mode != "site":
            raise RuntimeError(f"unknown network mode {network.mode!r}")
        if not self.config.address:
            raise RuntimeError("a multi-node gang needs the node's site address (XGPU_ADDRESS)")
        return {"network": self.config.gang_network, "shm_size": self.config.gang_shm_size}

    def _internet(self) -> dict[str, Any]:
        """An attempt with outbound internet (ci-runner: GitHub and package downloads), only on nodes
        whose operator allows it. Such images write to their own home, so the root stays writable and
        the container runs as their user (never root)."""
        if not self.config.allow_internet:
            raise RuntimeError("this node does not allow attempts with internet access (XGPU_ALLOW_INTERNET)")
        user = parse_user(self.config.internet_user)
        if user[0] == 0:
            raise RuntimeError("XGPU_INTERNET_USER must not be root")
        return {"network": self.config.internet_network, "read_only": False, "user": user}

    def _gang_env(self) -> dict[str, str]:
        """NCCL and gloo bind to the overlay NIC when the operator names it (the host has several)."""
        ifname = self.config.nccl_socket_ifname
        network = self.assignment.network
        if network is None or network.mode != "site" or not ifname:
            return {}
        return {"NCCL_SOCKET_IFNAME": ifname, "GLOO_SOCKET_IFNAME": ifname}

    async def _sync(self) -> None:
        """Uploads new or changed files of ``outputs.sync_dirs`` while the container runs (e.g.
        checkpoints, so a restarted gang resumes from them). Failures are retried at the next sync."""
        self._synced_at = self.clock()
        a = self.assignment
        if not a.outputs.sync_dirs or self._output_dir is None or a.outputs.upload is None:
            return
        settled = time.time_ns() - int(self.config.sync_settle_seconds * 1e9)
        files = workspace.settled_files(self._output_dir, a.outputs.sync_dirs, self._uploaded, older_than_ns=settled)
        for path, name, current in files:
            try:
                await self.transfer.upload(a.outputs.upload, a.outputs.prefix + name, path)
            except (OSError, RuntimeError) as exc:
                logger.warning("attempt %s: sync of %s failed (%s), retrying later", self.attempt_id, name, exc)
                return
            self._uploaded[name] = current
        if files:
            logger.info("attempt %s: synced %d files", self.attempt_id, len(files))

    async def _follow(self, handle: ContainerHandle) -> int:
        async def read() -> None:
            async for line in handle.lines():
                self._log.write(line + "\n")
                self.state.remember(line)
                self.batcher.add(line)
                progress = self.parser.feed(line)
                if progress is not None:
                    self.batcher.set_progress(progress)

        reader = asyncio.create_task(read())
        relay = asyncio.create_task(self._relay.run()) if self._relay is not None else None
        try:
            while not reader.done():
                await asyncio.wait({reader}, timeout=self.config.log_flush_seconds)
                if relay is not None and relay.done() and relay.exception() is not None:
                    raise relay.exception()  # e.g. the server token was revoked
                if self.clock() - self._synced_at >= self.config.sync_seconds:
                    await self._sync()
                if self.batcher.due(self.clock()):
                    await self._flush()
            reader.result()
        finally:
            for task in (reader, relay):
                if task is not None and not task.done():
                    task.cancel()
        return await handle.wait()

    async def _flush(self, final: bool = False) -> None:
        while self.batcher.has_data():
            lines, progress = self.batcher.take(self.clock())
            try:
                response = await send_with_retry(
                    self.client,
                    self.attempt_id,
                    event_payload(progress=progress, log_lines=lines),
                    tries=3 if final else 1,
                )
            except AuthError:
                raise
            except RETRYABLE as exc:
                logger.warning("attempt %s: could not send logs (%s), keeping them", self.attempt_id, exc)
                self.batcher.put_back(lines, progress)
                return
            if response.stop:
                await self.stop("backend answered stop")
                return
            if not final:
                return

    async def _upload_log(self, log: Path) -> None:
        """Best effort: the full container output to object storage (the backend keeps only a tail).
        Not for a stopped attempt, whose task already belongs to another one."""
        if self.assignment.log_upload is None or self.state.stop_requested or not log.is_file():
            return
        try:
            await self.transfer.put(self.assignment.log_upload, log)
        except Exception as exc:
            logger.warning("attempt %s: full log not uploaded (%s)", self.attempt_id, exc)

    async def _report_final(self) -> None:
        body = self.state.final_event()
        if body is None:
            return
        try:
            response = await send_with_retry(self.client, self.attempt_id, body, tries=self.final_event_tries)
            logger.info("attempt %s: reported %s (accepted=%s)", self.attempt_id, body["status"], response.accepted)
        except AuthError:
            raise
        except RETRYABLE:
            logger.exception("attempt %s: final status lost; the backend will time out its lease", self.attempt_id)

    # --- helpers -----------------------------------------------------------------------------

    def _raise_if_stopped(self) -> None:
        if self._stop.is_set():
            raise _Stopped

    async def _unless_stopped(self, work: Awaitable[Any]) -> Any:
        self._raise_if_stopped()
        task = asyncio.ensure_future(work)
        stopper = asyncio.create_task(self._stop.wait())
        try:
            await asyncio.wait({task, stopper}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopper.cancel()
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
            raise _Stopped
        return task.result()


class Agent:
    def __init__(
        self,
        config: Config,
        *,
        client: AgentClient,
        runner: ContainerRunner,
        transfer: Transfer,
        inventory: Callable[[], dict[str, Any]] | None = None,
        metrics: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.runner = runner
        self.transfer = transfer
        self.inventory = inventory or sysinfo.inventory
        self.metrics = metrics or sysinfo.metrics
        self.slots = Slots()  # sized by the backend (tasks_limit) on registration and every heartbeat
        self.executions: dict[int, AttemptExecution] = {}
        self._tasks: set[asyncio.Task] = set()
        self._fatal: BaseException | None = None
        self._wake = asyncio.Event()
        self._interval = 5.0

    async def register(self) -> SelfResponse:
        hardware = await asyncio.to_thread(self.inventory)
        payload = self_payload(
            gpu=hardware.get("gpu"),
            cpu=hardware.get("cpu"),
            ram=hardware.get("ram"),
            capabilities=self.config.capabilities,
            site=self.config.site,
            labels=self.config.labels or None,
            address=self.config.address,
        )
        result = await self.client.update_self(payload)
        for assignment in self.slots.resize(result.tasks_limit):
            self._launch(assignment)
        logger.info(
            "registered as server %s (site=%s, capabilities=%s, gpus=%d, tasks_limit=%d)",
            result.server_id, result.site, result.capabilities, len(payload["gpu"] or []), self.slots.limit,
        )  # fmt: skip
        return result

    async def run(self, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        delay = 1.0
        while True:  # the backend may not be up yet
            try:
                await self.register()
                break
            except AuthError:
                raise
            except RETRYABLE as exc:
                logger.warning("registration failed (%s), retrying in %.0fs", exc, delay)
                if await _wait(stop, delay):
                    return
                delay = min(60.0, delay * 2)
        await self.runner.cleanup_orphans()

        interval = 5.0
        failures = 0
        try:
            while not stop.is_set():
                if self._fatal is not None:
                    raise self._fatal
                self._wake.clear()
                try:
                    await self.heartbeat_once()
                    interval = self._interval
                    failures = 0
                except AuthError:
                    raise
                except RETRYABLE as exc:
                    failures += 1
                    interval = min(30.0, 2.0**failures)
                    logger.warning("heartbeat failed (%s), retrying in %.0fs", exc, interval)
                await _wait_any(stop, self._wake, interval)
        finally:
            await self.shutdown()

    async def heartbeat_once(self) -> None:
        metrics = await asyncio.to_thread(self.metrics, len(self.slots.running_ids))
        response = await self.client.heartbeat(self.slots.held_ids(), metrics)
        self._interval = max(0.01, response.heartbeat_interval_seconds)
        decision = self.slots.on_heartbeat(response)
        for attempt_id in decision.dropped_queued:
            logger.info("attempt %s cancelled before it started", attempt_id)
        for attempt_id in decision.stop_running:
            execution = self.executions.get(attempt_id)
            if execution is not None:
                await execution.stop("cancelled by backend")
        for assignment in decision.start:
            self._launch(assignment)

    def _launch(self, assignment: Assignment) -> None:
        logger.info(
            "attempt %s: job %s task %s (%s)",
            assignment.attempt_id, assignment.job_id, assignment.task_id, assignment.workload_type,
        )  # fmt: skip
        execution = AttemptExecution(
            assignment,
            config=self.config,
            client=self.client,
            runner=self.runner,
            transfer=self.transfer,
            slots=self.slots.limit,
        )
        self.executions[assignment.attempt_id] = execution
        task = asyncio.create_task(self._run_execution(execution), name=f"attempt-{assignment.attempt_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run_execution(self, execution: AttemptExecution) -> None:
        try:
            await execution.run()
        except AuthError as exc:
            self._fatal = exc
            self._wake.set()
        finally:
            self.executions.pop(execution.attempt_id, None)
            for assignment in self.slots.release(execution.attempt_id):
                self._launch(assignment)
            self._wake.set()  # heartbeat soon: a free slot may take new work

    async def shutdown(self) -> None:
        for execution in list(self.executions.values()):
            await execution.fail_and_stop("agent shut down")
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


async def _wait(event: asyncio.Event, timeout: float) -> bool:
    try:
        await asyncio.wait_for(event.wait(), timeout)
        return True
    except TimeoutError:
        return False


async def _wait_any(a: asyncio.Event, b: asyncio.Event, timeout: float) -> None:
    waiters = [asyncio.create_task(a.wait()), asyncio.create_task(b.wait())]
    try:
        await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for waiter in waiters:
            waiter.cancel()
