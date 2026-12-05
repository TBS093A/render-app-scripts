"""Agent against the real backend (branch feat/platform-core): PostgreSQL in docker, backend in a
subprocess (fake storage, scheduler on), the real agent loop with a fake container runner and fake file
transfer (fake storage hands out http://storage.invalid URLs). Fast; the real thing is tests/e2e.

Needs XGPU_IT_BACKEND_PYTHON (python 3.11 with application_v2/requirements.txt) and docker.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from functools import partial
from pathlib import Path

import pytest
from fakes import FakeRunner, FakeTransfer, Script, blender_script
from support import BackendApi, backend_env, backend_source, free_port, postgres, require_docker, wait_for_backend

from xgpu_agent.agent import Agent
from xgpu_agent.attempt import Phase
from xgpu_agent.config import Config
from xgpu_agent.protocol import AgentClient

pytestmark = pytest.mark.integration

BACKEND_PYTHON = os.getenv("XGPU_IT_BACKEND_PYTHON")


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    if not BACKEND_PYTHON:
        pytest.skip("XGPU_IT_BACKEND_PYTHON is not set (see README)")
    source = backend_source(tmp_path_factory.mktemp("backend-src"))
    require_docker()
    with postgres() as database_url:
        port = free_port()
        log_path = tmp_path_factory.mktemp("backend") / "backend.log"
        env = {**os.environ, **backend_env(database_url, XGPU_STORAGE_BACKEND="fake")}
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [BACKEND_PYTHON, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT,
            )  # fmt: skip
        url = f"http://127.0.0.1:{port}"
        try:
            wait_for_backend(url, alive=lambda: process.poll() is None, details=lambda: log_path.read_text()[-3000:])
            yield url
        finally:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()


def agent_for(url: str, token: str, work_dir: Path, runner, transfer) -> tuple[Agent, AgentClient]:
    config = Config(
        backend_url=url,
        server_token=token,
        site="it-lab",
        labels={"suite": "integration"},
        work_dir=work_dir,
        log_flush_seconds=0.2,
    )
    client = AgentClient(url, token)
    agent = Agent(
        config,
        client=client,
        runner=runner,
        transfer=transfer,
        inventory=lambda: {"gpu": [{"name": "Fake RTX", "memory": 24000}], "cpu": {"logical_cores": 8}, "ram": "32GB"},
        metrics=lambda running: {"running_attempts": running},
    )
    return agent, client


async def run_until(agent: Agent, client: AgentClient, condition, timeout: float) -> None:
    stop = asyncio.Event()
    task = asyncio.create_task(agent.run(stop))
    try:
        async with asyncio.timeout(timeout):
            while not await asyncio.to_thread(condition):
                if task.done():
                    task.result()
                    raise AssertionError("agent stopped early")
                await asyncio.sleep(0.3)
    finally:
        stop.set()
        await asyncio.wait_for(task, 30)
        await client.aclose()


def test_blender_render_job_runs_to_succeeded(backend, tmp_path):
    api = BackendApi(backend)
    user = api.user()
    model = api.model(user)
    server = api.server(user, tasks_limit=2)
    job = api.render_job(user, model["id"], frame_start=1, frame_end=10, frames_per_task=4, name="it-shot")
    assert len(job["tasks"]) == 3

    runner = FakeRunner(partial(blender_script, delay=0.15))
    transfer = FakeTransfer()
    agent, client = agent_for(backend, server["token"], tmp_path, runner, transfer)

    asyncio.run(run_until(agent, client, lambda: api.job(user, job["id"])["status"] == "SUCCEEDED", timeout=90))

    assert agent.slots.limit == 2  # the server's tasks_limit, from the backend
    assert {h.spec.slots for h in runner.handles} == {2}
    done = api.job(user, job["id"])
    assert done["progress"] == 1.0
    assert {t["status"] for t in done["tasks"]} == {"SUCCEEDED"}
    assert done["result"]["frames"] == 10

    # three containers with the frame ranges of the chunks
    command_ranges = sorted(
        (h.spec.command[h.spec.command.index("-s") + 1], h.spec.command[h.spec.command.index("-e") + 1])
        for h in runner.handles
    )
    assert command_ranges == [("1", "4"), ("5", "8"), ("9", "10")]
    assert all(h.spec.mounts[0][1] == "/work" for h in runner.handles)
    # the model came from a presigned GET, the frames went up through the presigned POST
    assert len(transfer.downloads) == 3
    assert all(url.endswith(model["path"] + "?signature=fake") for url, _ in transfer.downloads)
    prefix = f"{job['user_id']}/renders/{job['id']}/"
    assert sorted(key for _, key, _, _ in transfer.uploads) == [f"{prefix}frame_{f:04d}.png" for f in range(1, 11)]

    # every task ran once, on this node, and was reported RUNNING before it finished
    attempts = [a for t in done["tasks"] for a in t["attempt_list"]]
    assert len(attempts) == 3
    assert all(a["server_id"] == server["id"] and a["started_at"] and a["status"] == "SUCCEEDED" for a in attempts)
    assert api.get(user, f"/servers/{server['id']}")["site"] == "it-lab"


def test_cancelled_job_stops_the_container(backend, tmp_path):
    api = BackendApi(backend)
    user = api.user()
    model = api.model(user)
    server = api.server(user, tasks_limit=1)
    job = api.render_job(user, model["id"], frame_start=1, frame_end=4, frames_per_task=4)

    runner = FakeRunner(Script(lines=["Fra:1 Mem:1M"], hang=True))
    transfer = FakeTransfer()
    agent, client = agent_for(backend, server["token"], tmp_path, runner, transfer)

    def running_then_cancel() -> bool:
        if not runner.handles:
            return False
        state = api.job(user, job["id"])
        if state["status"] == "RUNNING":
            api.cancel(user, job["id"])
        return state["status"] == "CANCELLED" and all(h.stopped for h in runner.handles) and not agent.executions

    asyncio.run(run_until(agent, client, running_then_cancel, timeout=60))

    assert api.job(user, job["id"])["status"] == "CANCELLED"
    assert runner.handles[0].stopped
    assert transfer.uploads == []
    assert not any(e.state.phase == Phase.FAILED for e in agent.executions.values())


def test_agent_follows_tasks_limit_changed_by_the_owner(backend, tmp_path):
    api = BackendApi(backend)
    user = api.user()
    server = api.server(user, tasks_limit=1)
    agent, client = agent_for(backend, server["token"], tmp_path, FakeRunner(), FakeTransfer())
    changed = []

    def resized() -> bool:
        if not changed and agent.slots.limit == 1:  # registered with the initial limit
            api.update_server(user, server["id"], tasks_limit=3)
            changed.append(True)
        return agent.slots.limit == 3

    asyncio.run(run_until(agent, client, resized, timeout=30))
