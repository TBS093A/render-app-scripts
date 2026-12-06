"""Pure logic: progress parsing, log batching, attempt state machine, paths, slots, protocol parsing."""

from pathlib import Path

import pytest

from xgpu_agent.attempt import AttemptState, InvalidTransition, PathError, Phase, exit_error, plan_paths, to_host
from xgpu_agent.config import Config, ConfigError
from xgpu_agent.progress import LogBatcher, ProgressParser
from xgpu_agent.protocol import (
    MAX_LOG_LINES_PER_EVENT,
    Assignment,
    HeartbeatResponse,
    ProgressSpec,
    Requirements,
    SelfResponse,
    event_payload,
)
from xgpu_agent.slots import Slots
from xgpu_agent.sysinfo import parse_nvidia_smi
from xgpu_agent.transfer import upload_form_fields

BLENDER_ASSIGNMENT = {
    "attempt_id": 7,
    "job_id": "job-1",
    "task_id": 3,
    "workload_type": "blender-render",
    "rank": 0,
    "group_size": 1,
    "lease_seconds": 60,
    "image": "linuxserver/blender:4.2.3",
    "command": ["blender", "-b", "/work/in/scene.blend", "-o", "/work/out/frame_####", "-s", "5", "-e", "8", "-a"],
    "env": {},
    "inputs": [{"url": "http://s/xgpu/1/scene.blend?signature=fake", "path": "/work/in/scene.blend"}],
    "outputs": {
        "local_dir": "/work/out",
        "prefix": "1/renders/job-1/",
        "upload": {"url": "http://s/xgpu", "fields": {"key": "1/renders/job-1/${filename}", "policy": "p"}},
    },
    "progress": {"pattern": r"Fra:(\d+)", "kind": "frame", "frame_start": 5, "frame_end": 8},
}


def assignment(attempt_id: int = 7, **changes) -> Assignment:
    return Assignment.from_dict({**BLENDER_ASSIGNMENT, "attempt_id": attempt_id, **changes})


# --- progress ------------------------------------------------------------------------------------


def test_frame_progress_follows_the_spec_formula():
    parser = ProgressParser(ProgressSpec(pattern=r"Fra:(\d+)", kind="frame", frame_start=5, frame_end=8))
    assert parser.feed("Fra:5 Mem:1M | Synchronizing") == 0.25
    assert parser.feed("Fra:5 Mem:2M | Rendering") is None  # same frame, no change
    assert parser.feed("Saved: /work/out/frame_0005.png") is None
    assert parser.feed("Fra:7 Mem:2M") == 0.75
    assert parser.feed("Fra:6 Mem:2M") is None  # never goes back
    assert parser.feed("Fra:8") == 1.0
    assert parser.feed("Fra:99") is None  # clamped to 1.0, no change
    assert parser.value == 1.0


def test_fraction_percent_and_missing_spec():
    assert ProgressParser(ProgressSpec(pattern=r"p=([\d.]+)", kind="fraction")).feed("p=0.4") == 0.4
    assert ProgressParser(ProgressSpec(pattern=r"(\d+)%", kind="percent")).feed("done 30%") == 0.3
    assert ProgressParser(ProgressSpec(pattern=r"x", kind="unknown")).feed("x") is None
    assert ProgressParser(None).feed("Fra:1") is None
    assert ProgressParser(ProgressSpec(pattern=r"Fra:(\d+)", kind="frame")).feed("Fra:1") is None  # no range


def test_log_batcher_flushes_every_interval_and_caps_events():
    batcher = LogBatcher(interval=1.0)
    assert not batcher.due(0.0)
    batcher.add("a\n")
    assert batcher.due(0.0)  # first batch goes out at once (RUNNING already sent)
    assert batcher.take(0.0) == (["a"], None)
    batcher.add("b")
    batcher.set_progress(0.5)
    assert not batcher.due(0.5)
    assert batcher.due(1.0)
    assert batcher.take(1.0) == (["b"], 0.5)
    for i in range(MAX_LOG_LINES_PER_EVENT + 5):
        batcher.add(str(i))
    assert batcher.due(1.1)  # a full event is due right away
    lines, _ = batcher.take(1.1)
    assert len(lines) == MAX_LOG_LINES_PER_EVENT
    assert batcher.take(1.2)[0] == [str(i) for i in range(MAX_LOG_LINES_PER_EVENT, MAX_LOG_LINES_PER_EVENT + 5)]


def test_log_batcher_put_back_and_bounded_buffer():
    batcher = LogBatcher(interval=1.0, max_buffer=3)
    for line in "abcde":
        batcher.add(line)
    lines, _ = batcher.take(0.0)
    assert lines == ["[xgpu-agent] 2 log lines dropped", "c", "d", "e"]
    batcher.add("f")
    batcher.set_progress(0.2)
    lines, progress = batcher.take(1.0)
    batcher.put_back(lines, progress)
    assert batcher.progress == 0.2
    batcher.put_back([], 0.1)  # a smaller unsent value does not replace a newer one
    assert batcher.progress == 0.2
    batcher.put_back([], 0.3)
    assert batcher.take(2.0) == (["f"], 0.3)


# --- attempt state -------------------------------------------------------------------------------


def test_attempt_happy_path_and_final_event():
    state = AttemptState(1)
    for phase in (Phase.STARTING, Phase.RUNNING, Phase.UPLOADING, Phase.SUCCEEDED):
        state.to(phase)
    assert state.terminal
    assert state.final_event() == {"status": "SUCCEEDED", "progress": 1.0}
    with pytest.raises(InvalidTransition):
        state.to(Phase.RUNNING)


def test_attempt_failure_carries_log_tail():
    state = AttemptState(1)
    state.to(Phase.STARTING)
    state.to(Phase.RUNNING)
    for i in range(50):
        state.remember(f"line {i}")
    assert state.fail(exit_error(1))
    event = state.final_event()
    assert event["status"] == "FAILED"
    assert event["error"].startswith("container exited with code 1")
    assert "line 49" in event["error"] and "line 9\n" not in event["error"]
    assert not state.fail("again")  # first error wins


def test_stopped_attempt_reports_nothing_and_cannot_fail_afterwards():
    state = AttemptState(1)
    state.to(Phase.STARTING)
    assert state.stop("cancelled")
    assert not state.stop("twice")
    assert not state.fail("container killed")
    assert state.final_event() is None
    with pytest.raises(InvalidTransition):
        state.to(Phase.RUNNING)


def test_paths_are_mapped_under_the_attempt_dir(tmp_path):
    paths = plan_paths(assignment(), tmp_path)
    assert paths.work == tmp_path / "attempt-7" / "work"
    assert paths.inputs == [(BLENDER_ASSIGNMENT["inputs"][0]["url"], paths.work / "in" / "scene.blend")]
    assert paths.output_dir == paths.work / "out"
    assert paths.mounts == [(paths.work, "/work")]


@pytest.mark.parametrize("bad", ["/etc/passwd", "/work/../etc/passwd", "relative/file", "/workshop/x"])
def test_paths_outside_work_are_rejected(bad):
    with pytest.raises(PathError):
        to_host(bad, Path("/tmp/w"))


# --- slots ---------------------------------------------------------------------------------------


def beat(assignments=(), cancel=(), tasks_limit=None):
    return HeartbeatResponse(
        assignments=list(assignments), cancel=list(cancel), heartbeat_interval_seconds=1, tasks_limit=tasks_limit
    )


def test_slots_follow_the_backend_tasks_limit():
    slots = Slots()
    assert slots.limit == 1  # until the backend says otherwise
    decision = slots.on_heartbeat(beat([assignment(1), assignment(2), assignment(3)], tasks_limit=2))
    assert [a.attempt_id for a in decision.start] == [1, 2]
    # the owner lowers the limit: running attempts go on, nothing new starts
    assert slots.on_heartbeat(beat(tasks_limit=1)).start == []
    assert slots.release(1) == []
    assert slots.release(2) == [assignment(3)]
    # and raises it again (PUT /self answer or a heartbeat)
    slots.on_heartbeat(beat([assignment(4)]))
    assert [a.attempt_id for a in slots.resize(3)] == [4]
    assert slots.resize(None) == [] and slots.limit == 3


def test_slots_respect_tasks_limit_and_queue_the_rest():
    slots = Slots(limit=2)
    decision = slots.on_heartbeat(beat([assignment(1), assignment(2), assignment(3)]))
    assert [a.attempt_id for a in decision.start] == [1, 2]
    assert slots.queued_ids == [3]
    assert slots.held_ids() == [1, 2, 3]  # queued ones are reported too, so their lease is renewed
    # the backend delivers ASSIGNED attempts again until they are reported; no duplicates
    assert slots.on_heartbeat(beat([assignment(3)])).start == []
    assert [a.attempt_id for a in slots.release(1)] == [3]
    assert slots.held_ids() == [2, 3]


def test_slots_cancel_running_and_queued():
    slots = Slots(limit=1)
    slots.on_heartbeat(beat([assignment(1), assignment(2)]))
    decision = slots.on_heartbeat(beat(cancel=[1, 2, 99]))
    assert decision.stop_running == [1]
    assert decision.dropped_queued == [2]
    assert slots.held_ids() == [1]  # running one stays held until its runner finishes
    assert slots.release(1) == []
    assert slots.held_ids() == []


def test_assignment_cancelled_in_the_same_heartbeat_is_not_started():
    slots = Slots(limit=1)
    assert slots.on_heartbeat(beat([assignment(5)], cancel=[5])).start == []
    assert slots.held_ids() == []


# --- protocol / adapters -------------------------------------------------------------------------


def test_assignment_parsing():
    a = assignment()
    assert a.inputs[0].path == "/work/in/scene.blend"
    assert a.outputs.upload.fields["policy"] == "p"
    assert a.progress == ProgressSpec(pattern=r"Fra:(\d+)", kind="frame", frame_start=5, frame_end=8)
    assert a.requirements == Requirements(gpu=True, min_gpu_memory_mb=0)  # backend default when absent
    gang = Assignment.from_dict({**BLENDER_ASSIGNMENT, "outputs": {}, "progress": None, "inputs": []})
    assert gang.outputs.upload is None and gang.progress is None
    cpu = assignment(requirements={"gpu": False, "min_gpu_memory_mb": 0})
    assert cpu.requirements.gpu is False


def test_heartbeat_and_self_responses_carry_tasks_limit():
    data = {"assignments": [BLENDER_ASSIGNMENT], "cancel": [3], "heartbeat_interval_seconds": 2, "tasks_limit": 4}
    response = HeartbeatResponse.from_dict(data)
    assert response.tasks_limit == 4 and response.cancel == [3] and response.assignments[0].attempt_id == 7
    assert HeartbeatResponse.from_dict({}).tasks_limit is None
    me = SelfResponse.from_dict(
        {"server_id": 9, "status": "ONLINE", "capabilities": ["x"], "site": "lab", "tasks_limit": 2}
    )
    assert me == SelfResponse(server_id=9, capabilities=["x"], site="lab", tasks_limit=2)


def test_event_payload_respects_backend_limits():
    body = event_payload(progress=1.7, log_lines=[str(i) for i in range(1500)], error="x" * 20_000)
    assert body["progress"] == 1.0
    assert len(body["log_lines"]) == MAX_LOG_LINES_PER_EVENT and body["log_lines"][-1] == "1499"
    assert len(body["error"]) == 10_000
    assert event_payload(status="RUNNING") == {"status": "RUNNING"}


def test_upload_key_overrides_filename_template():
    a = assignment()
    fields = upload_form_fields(a.outputs.upload, a.outputs.prefix + "frame_0005.png")
    assert fields == {"key": "1/renders/job-1/frame_0005.png", "policy": "p"}


def test_nvidia_smi_parsing():
    out = "0, NVIDIA GeForce RTX 4090, 24564, 1200, 37\n1, Tesla T4, 15360, [N/A], [N/A]\n"
    assert parse_nvidia_smi(out) == [
        {"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory": 24564, "memory_used": 1200, "utilization": 37},
        {"index": 1, "name": "Tesla T4", "memory": 15360, "memory_used": None, "utilization": None},
    ]


def test_config_from_env():
    config = Config.from_env(
        {
            "XGPU_BACKEND_URL": "http://b:9090",
            "XGPU_SERVER_TOKEN": "t",
            "XGPU_CAPABILITIES": "blender-render, test-gang",
            "XGPU_SITE": "lab",
            "XGPU_LABELS": "rack=a,zone = 1",
            "XGPU_WORK_DIR": "/data/x",
            "XGPU_GPUS": "device=0",
            "XGPU_SLOT_CPUS": "2.5",
            "XGPU_SLOT_MEMORY_MB": "8192",
            "XGPU_DOCKER_EXTRA_ARGS": "--shm-size 8g",
            "XGPU_ADDRESS": "10.8.0.3",
            "XGPU_SYNC_SECONDS": "30",
        }
    )
    assert config.capabilities == ["blender-render", "test-gang"]
    assert config.labels == {"rack": "a", "zone": "1"}
    assert config.work_dir == Path("/data/x") and config.gpus == "device=0"
    assert config.slot_cpus == 2.5 and config.slot_memory_mb == 8192
    assert config.docker_extra_args == ("--shm-size", "8g")
    assert config.address == "10.8.0.3" and config.sync_seconds == 30.0
    defaults = Config.from_env({"XGPU_BACKEND_URL": "http://b", "XGPU_SERVER_TOKEN": "t"})
    assert defaults.capabilities == ["blender-render"] and defaults.site is None
    assert (defaults.gpus, defaults.container_user, defaults.container_network) == ("auto", "auto", "none")
    assert defaults.slot_cpus is None and defaults.slot_memory_mb is None
    assert defaults.address is None and (defaults.gang_network, defaults.gang_shm_size) == ("host", "1g")
    base = {"XGPU_BACKEND_URL": "http://b", "XGPU_SERVER_TOKEN": "t"}
    for bad in (
        {"XGPU_SERVER_TOKEN": ""},
        {"XGPU_LABELS": "nokey"},
        {"XGPU_SLOT_MEMORY_MB": "64"},
        {"XGPU_SLOT_CPUS": "x"},
        {"XGPU_ADDRESS": "10.0.0.1; rm -rf /"},
    ):
        with pytest.raises(ConfigError):
            Config.from_env({**base, **bad})


def test_gang_network_sync_dirs_and_address_travel_in_the_protocol():
    from xgpu_agent.protocol import NetworkSpec, self_payload

    outputs = {"local_dir": "/work/out", "sync_dirs": ["ckpt"]}
    gang = assignment(network={"mode": "site", "ports": [29512]}, outputs=outputs)
    assert gang.network == NetworkSpec(mode="site", ports=(29512,)) and gang.outputs.sync_dirs == ("ckpt",)
    assert assignment().network is None and assignment().outputs.sync_dirs == ()
    payload = self_payload(gpu=None, cpu=None, ram=None, capabilities=[], site="lab", labels=None, address="10.8.0.2")
    assert payload["address"] == "10.8.0.2"
