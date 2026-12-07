"""Attempt execution and the agent loop against fakes (no docker, no backend)."""

import asyncio
import json
from dataclasses import replace
from functools import partial

import pytest
from fakes import FakeClient, FakeRunner, FakeTransfer, Script, blender_script
from test_logic import assignment

from xgpu_agent.agent import Agent, AttemptExecution
from xgpu_agent.attempt import Phase
from xgpu_agent.config import Config
from xgpu_agent.protocol import HeartbeatResponse


@pytest.fixture
def config(tmp_path):
    return Config(backend_url="http://backend", server_token="t", work_dir=tmp_path, log_flush_seconds=0.05)


def execute(config, runner, transfer=None, client=None, a=None):
    client = client or FakeClient()
    transfer = transfer or FakeTransfer()
    execution = AttemptExecution(a or assignment(), config=config, client=client, runner=runner, transfer=transfer)
    return execution, client, transfer


def test_successful_render_reports_running_progress_logs_and_uploads(config):
    runner = FakeRunner(blender_script)
    execution, client, transfer = execute(config, runner)
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED

    assert client.statuses(7) == ["RUNNING", "SUCCEEDED"]
    bodies = [body for _, body in client.events]
    assert bodies[0] == {"status": "RUNNING"}
    logged = [line for body in bodies for line in body.get("log_lines", [])]
    assert logged[0].startswith("Fra:5") and "Saved: frame 8" in logged
    progress = [body["progress"] for body in bodies[1:-1] if "progress" in body]
    assert progress[-1] == 1.0 and progress == sorted(progress)

    spec = runner.handles[0].spec
    assert spec.name == "xgpu-attempt-7" and spec.image == "linuxserver/blender:4.2.3"
    assert spec.mounts == [(config.work_dir / "attempt-7" / "work", "/work")]
    assert spec.env["XGPU_ATTEMPT_ID"] == "7"
    assert spec.gpu is True and spec.slots == 1  # requirements default to a GPU task
    assert transfer.downloads[0][1].name == "scene.blend"
    assert [key for _, key, _, _ in transfer.uploads] == [f"1/renders/job-1/frame_000{f}.png" for f in (5, 6, 7, 8)]
    assert not (config.work_dir / "attempt-7").exists()  # work dir cleaned up


def test_cpu_task_asks_for_a_container_without_gpu(config):
    runner = FakeRunner(blender_script)
    cpu = assignment(requirements={"gpu": False, "min_gpu_memory_mb": 0})
    execution, _, _ = execute(config, runner, a=cpu)
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    assert runner.handles[0].spec.gpu is False


def test_progress_is_batched_about_once_per_flush_interval(config):
    runner = FakeRunner(partial(blender_script, delay=0.02))  # 8 lines, ~0.16 s, flush every 0.05 s
    execution, client, _ = execute(config, runner)
    asyncio.run(execution.run())
    progress_events = [b for _, b in client.events if "status" not in b]
    assert 2 <= len(progress_events) <= 6  # batched, not one event per line


def test_non_zero_exit_reports_failed_with_log_tail_and_uploads_nothing(config):
    runner = FakeRunner(Script(lines=["Fra:5", "CUDA error: out of memory"], code=1, files={"/work/out/x.png": b""}))
    execution, client, transfer = execute(config, runner)
    assert asyncio.run(execution.run()) == Phase.FAILED
    final = client.events[-1][1]
    assert final["status"] == "FAILED"
    assert "exited with code 1" in final["error"] and "CUDA error: out of memory" in final["error"]
    assert transfer.uploads == []


def test_download_failure_fails_the_attempt_without_starting_a_container(config):
    runner = FakeRunner()
    execution, client, _ = execute(config, runner, transfer=FakeTransfer(fail_download=True))
    assert asyncio.run(execution.run()) == Phase.FAILED
    assert client.statuses(7) == ["RUNNING", "FAILED"]
    assert "download failed" in client.events[-1][1]["error"]
    assert runner.handles == []


LOGGED = assignment(log={"upload": "http://storage/1/logs/job-1/7.log?sig"})


@pytest.mark.parametrize(
    ("script", "phase"),
    [
        (Script(lines=["Fra:5", "Saved: frame 5"]), Phase.SUCCEEDED),
        (Script(lines=["Fra:5", "CUDA error: out of memory"], code=1), Phase.FAILED),
    ],
)
def test_full_log_is_uploaded_before_the_final_status(config, script, phase):
    class Ordered(FakeTransfer):
        async def put(self, url, source):
            await super().put(url, source)
            self.events_before_log = len(client.events)

    client = FakeClient()
    transfer = Ordered()
    execution, _, _ = execute(config, FakeRunner(script), transfer=transfer, client=client, a=LOGGED)
    assert asyncio.run(execution.run()) == phase
    assert transfer.puts == [("http://storage/1/logs/job-1/7.log?sig", "\n".join(script.lines) + "\n")]
    assert client.statuses(7)[-1] == phase.value
    final_index = len(client.events) - 1
    assert final_index == transfer.events_before_log  # the final status is the first event after the log


def test_failed_log_upload_does_not_fail_the_attempt(config):
    class Broken(FakeTransfer):
        async def put(self, url, source):
            raise RuntimeError("upload of attempt.log failed: 403")

    execution, client, _ = execute(config, FakeRunner(blender_script), transfer=Broken(), a=LOGGED)
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    assert client.statuses(7) == ["RUNNING", "SUCCEEDED"]


def test_backend_stop_answer_stops_the_container_and_sends_no_final_status(config):
    runner = FakeRunner(Script(lines=["Fra:5"], hang=True))
    client = FakeClient(stop_after=2)  # RUNNING accepted, first log batch answered with stop
    execution, client, transfer = execute(config, runner, client=client, a=LOGGED)
    assert asyncio.run(asyncio.wait_for(execution.run(), 5)) == Phase.STOPPED
    assert runner.handles[0].stopped
    assert client.statuses(7) == ["RUNNING"]
    assert transfer.puts == []  # a stopped attempt's task belongs to another attempt now


def test_stop_while_downloading_aborts_before_the_container(config):
    runner = FakeRunner()
    execution, client, _ = execute(config, runner, transfer=FakeTransfer(block=True))

    async def scenario():
        task = asyncio.create_task(execution.run())
        await asyncio.sleep(0.05)
        await execution.stop("cancelled by backend")
        return await asyncio.wait_for(task, 2)

    assert asyncio.run(scenario()) == Phase.STOPPED
    assert runner.handles == [] and client.statuses(7) == ["RUNNING"]


def test_invalid_input_path_fails_the_attempt(config):
    bad = assignment(inputs=[{"url": "http://s/x", "path": "/etc/passwd"}])
    execution, client, _ = execute(config, FakeRunner(), a=bad)
    assert asyncio.run(execution.run()) == Phase.FAILED
    assert "outside /work" in client.events[-1][1]["error"]


# --- agent loop ----------------------------------------------------------------------------------


def make_agent(config, client, runner, transfer=None):
    return Agent(
        config,
        client=client,
        runner=runner,
        transfer=transfer or FakeTransfer(),
        inventory=lambda: {"gpu": [{"name": "RTX", "memory": 24000}], "cpu": {"logical_cores": 8}, "ram": "32GB"},
        metrics=lambda running: {"running_attempts": running},
    )


def test_agent_registers_runs_assignments_within_tasks_limit_and_cancels(config):
    client = FakeClient(tasks_limit=2)  # the backend's tasks_limit, given at registration
    hang = Script(lines=["Fra:5"], hang=True)
    runner = FakeRunner(lambda spec: hang if spec.name == "xgpu-attempt-3" else blender_script(spec, delay=0.05))
    agent = make_agent(config, client, runner)
    client.responses = [HeartbeatResponse([assignment(1), assignment(2), assignment(3)], [], 0.05)]

    async def scenario():
        stop = asyncio.Event()
        task = asyncio.create_task(agent.run(stop))
        # attempts 1 and 2 run (limit 2), 3 waits; then 3 starts and hangs until cancelled
        while 3 not in agent.executions or agent.executions[3].state.phase != Phase.RUNNING:
            await asyncio.sleep(0.01)
        client.responses.append(HeartbeatResponse([], [3], 0.05))
        while agent.slots.held_ids():
            await asyncio.sleep(0.01)
        stop.set()
        await asyncio.wait_for(task, 2)

    asyncio.run(asyncio.wait_for(scenario(), 10))

    payload = client.self_payloads[0]
    assert payload["capabilities"] == ["blender-render"] and payload["gpu"][0]["memory"] == 24000
    assert runner.cleaned
    assert client.statuses(1) == ["RUNNING", "SUCCEEDED"] and client.statuses(2) == ["RUNNING", "SUCCEEDED"]
    assert client.statuses(3) == ["RUNNING"]  # stopped by the backend: no final status
    assert next(h for h in runner.handles if h.spec.name == "xgpu-attempt-3").stopped
    # every held attempt (also the queued one) was reported in a heartbeat
    assert any(set(ids) == {1, 2, 3} for ids in client.heartbeats), client.heartbeats
    # never more than two at once: attempt 3 started only after 1 or 2 finished
    starts = [h.spec.name for h in runner.handles]
    assert starts.index("xgpu-attempt-3") == 2
    # each container is sized for a host shared by two slots
    assert {h.spec.slots for h in runner.handles} == {2}


def test_agent_shutdown_fails_running_attempts(config):
    client = FakeClient()
    runner = FakeRunner(Script(lines=["Fra:5"], hang=True))
    agent = make_agent(config, client, runner)
    client.responses = [HeartbeatResponse([assignment(1)], [], 0.05)]

    async def scenario():
        stop = asyncio.Event()
        task = asyncio.create_task(agent.run(stop))
        while 1 not in agent.executions or agent.executions[1].state.phase != Phase.RUNNING:
            await asyncio.sleep(0.01)
        stop.set()
        await asyncio.wait_for(task, 2)

    asyncio.run(asyncio.wait_for(scenario(), 10))
    assert client.statuses(1) == ["RUNNING", "FAILED"]
    assert client.events[-1][1]["error"].startswith("agent shut down")


# --- multi-node gangs (pytorch-ddp): network and checkpoint sync ---------------------------------

GANG = {"mode": "site", "ports": [29_512]}
TRAINING_OUTPUTS = {
    "local_dir": "/work/out",
    "prefix": "1/datasets/job-1/",
    "upload": {"url": "http://minio/xgpu", "fields": {}},
    "sync_dirs": ["checkpoints"],
}


def test_a_gang_runs_on_the_gang_network_with_a_bigger_shm(config):
    runner = FakeRunner()
    gang_config = replace(config, address="10.8.0.1")
    execution, _, _ = execute(gang_config, runner, a=assignment(network=GANG))
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    spec = runner.handles[0].spec
    assert (spec.network, spec.shm_size) == ("host", "1g")
    assert "NCCL_SOCKET_IFNAME" not in spec.env  # not configured


def test_a_gang_binds_nccl_and_gloo_to_the_named_overlay_nic(config):
    runner = FakeRunner()
    gang_config = replace(config, address="10.8.0.1", nccl_socket_ifname="wg0")
    execution, _, _ = execute(gang_config, runner, a=assignment(network=GANG))
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    env = runner.handles[0].spec.env
    assert (env["NCCL_SOCKET_IFNAME"], env["GLOO_SOCKET_IFNAME"]) == ("wg0", "wg0")
    single = FakeRunner()
    plain, _, _ = execute(gang_config, single)
    asyncio.run(plain.run())
    assert "NCCL_SOCKET_IFNAME" not in single.handles[0].spec.env  # a single-node attempt is left alone


def test_a_gang_on_a_node_without_an_address_fails_before_starting(config):
    runner = FakeRunner()
    execution, client, _ = execute(config, runner, a=assignment(network=GANG))
    assert asyncio.run(execution.run()) == Phase.FAILED
    assert runner.handles == [] and "XGPU_ADDRESS" in client.events[-1][1]["error"]


def test_checkpoints_are_uploaded_while_running_and_not_again_at_the_end(config):
    syncing = replace(config, sync_seconds=0.05, sync_settle_seconds=0.0)
    runner = FakeRunner(
        Script(
            lines=["step 1", "step 2", "step 3", "step 4"],
            delay=0.05,
            early_files={"/work/out/checkpoints/step_1.pt": b"state", "/work/out/notes.txt": b"later"},
            files={"/work/out/model.pt": b"weights"},
        )
    )
    execution, _, transfer = execute(syncing, runner, a=assignment(outputs=TRAINING_OUTPUTS))
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    keys = [key for _, key, _, _ in transfer.uploads]
    assert keys[0] == "1/datasets/job-1/checkpoints/step_1.pt"  # before the container ended
    assert sorted(keys) == sorted(
        ["1/datasets/job-1/checkpoints/step_1.pt", "1/datasets/job-1/model.pt", "1/datasets/job-1/notes.txt"]
    )  # each once: the synced checkpoint is not sent again


# --- internet attempts (ci-runner) -------------------------------------------------------------

INTERNET = {"mode": "internet"}


def test_an_internet_attempt_runs_on_the_internet_network_as_its_image_user(config):
    runner = FakeRunner()
    allowed = replace(config, allow_internet=True, nccl_socket_ifname="wg0")
    execution, _, _ = execute(allowed, runner, a=assignment(network=INTERNET))
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    spec = runner.handles[0].spec
    assert (spec.network, spec.read_only, spec.user) == ("bridge", False, (1001, 1001))
    assert "NCCL_SOCKET_IFNAME" not in spec.env  # not a gang


def test_an_internet_attempt_fails_before_starting_unless_the_node_allows_it(config):
    runner = FakeRunner()
    execution, client, _ = execute(config, runner, a=assignment(network=INTERNET))
    assert asyncio.run(execution.run()) == Phase.FAILED
    assert runner.handles == [] and "XGPU_ALLOW_INTERNET" in client.events[-1][1]["error"]


def test_an_internet_attempt_never_runs_as_root(config):
    runner = FakeRunner()
    root = replace(config, allow_internet=True, internet_user="0:0")
    execution, client, _ = execute(root, runner, a=assignment(network=INTERNET))
    assert asyncio.run(execution.run()) == Phase.FAILED
    assert runner.handles == [] and "root" in client.events[-1][1]["error"]


# --- inference endpoint replicas ---------------------------------------------------------------

REQUEST_ID = "11111111-2222-3333-4444-555555555555"
RELAY = {"requests": "/work/in/requests", "responses": "/work/out/responses"}


def test_a_replica_gets_its_requests_and_its_answers_are_sent_back(config):
    answer = json.dumps({"output": {"text": "Hi"}}).encode()
    runner = FakeRunner(Script(lines=["Ready", "x", "y", "z"], delay=0.1, early_files={f"/work/out/responses/{REQUEST_ID}.json": answer}))
    kept = replace(config, keep_work_dirs=True)
    client = FakeClient()
    client.queued = [{"id": REQUEST_ID, "input": {"prompt": "Hello"}}]
    execution, _, _ = execute(kept, runner, client=client, a=assignment(relay=RELAY, outputs={}))
    assert asyncio.run(execution.run()) == Phase.SUCCEEDED
    assert client.answers == [{"id": REQUEST_ID, "output": {"text": "Hi"}}]
    request = runner.handles[0].host(f"/work/in/requests/{REQUEST_ID}.json")
    assert json.loads(request.read_text()) == {"prompt": "Hello"}  # nobody took it in the fake
