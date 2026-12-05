"""A real render, end to end, with nothing faked:

    PostgreSQL + MinIO + backend image (feat/platform-core, XGPU_STORAGE_BACKEND=minio) in docker,
    the agent CLI (`python -m xgpu_agent`) with the real docker runner and the headless Blender image,
    a generated .blend, Cycles on the CPU (works on hosts without NVIDIA).

Checks: job SUCCEEDED, every frame in MinIO under the job's prefix, a ThreeDRender record.
Run with `pytest -m e2e` after `docker build -t xgpu-blender:4.2.23 images/blender`.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from support import (
    BackendApi,
    backend_env,
    backend_source,
    container,
    docker,
    free_port,
    logs,
    minio,
    postgres,
    require_docker,
    wait_for_backend,
    wait_until,
)

pytestmark = pytest.mark.e2e

BLENDER_IMAGE = os.getenv("XGPU_E2E_BLENDER_IMAGE", "xgpu-blender:4.2.23")
BACKEND_IMAGE = "xgpu-backend:e2e"
SCENE_SCRIPT = Path(__file__).with_name("make_scene.py")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    require_docker()
    source = backend_source(tmp_path_factory.mktemp("backend-src"))
    if docker("image", "inspect", BLENDER_IMAGE, check=False).returncode != 0:
        pytest.skip(f"{BLENDER_IMAGE} is missing: docker build -t {BLENDER_IMAGE} images/blender")
    docker("build", "-q", "-t", BACKEND_IMAGE, str(source))
    with postgres() as database_url, minio() as s3:
        port = free_port()
        env = backend_env(
            database_url,
            XGPU_STORAGE_BACKEND="minio",
            MINIO_URL=s3.endpoint,
            MINIO_SECURE="false",
            MINIO_ADMIN_ACCESS_KEY=s3.access_key,
            MINIO_ADMIN_SECRET_KEY=s3.secret_key,
            XGPU_STORAGE_BUCKET=s3.bucket,
            XGPU_BLENDER_IMAGE=BLENDER_IMAGE,
        )
        env_args = [arg for key, value in env.items() for arg in ("-e", f"{key}={value}")]
        command = ["uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)]
        # host network: the presigned URLs name 127.0.0.1:<minio port>, valid for the backend and the agent
        with container("xgpu-test-backend", "--network", "host", *env_args, BACKEND_IMAGE, *command) as name:
            url = f"http://127.0.0.1:{port}"
            running = ["inspect", "-f", "{{.State.Running}}", name]
            wait_for_backend(
                url, alive=lambda: docker(*running, check=False).stdout.strip() == "true", details=lambda: logs(name)
            )
            yield url, s3, name


@pytest.fixture(scope="module")
def scene(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("scene")
    docker(
        "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{SCENE_SCRIPT.parent}:/scripts:ro", "-v", f"{out}:/work",
        BLENDER_IMAGE, "blender", "-b", "--factory-startup",
        "--python", "/scripts/make_scene.py", "--", "/work/scene.blend",
    )  # fmt: skip
    return out / "scene.blend"


def start_agent(url: str, token: str, work_dir: Path, log_path: Path) -> subprocess.Popen:
    env = {
        **os.environ,
        "XGPU_BACKEND_URL": url,
        "XGPU_SERVER_TOKEN": token,
        "XGPU_CAPABILITIES": "blender-render",
        "XGPU_SITE": "e2e",
        "XGPU_WORK_DIR": str(work_dir),
        "XGPU_LOG_FLUSH_SECONDS": "0.5",
    }
    with log_path.open("w") as log:
        return subprocess.Popen([sys.executable, "-m", "xgpu_agent"], env=env, stdout=log, stderr=subprocess.STDOUT)


def test_blender_job_renders_on_cpu_into_minio(stack, scene, tmp_path):
    url, s3, backend_container = stack
    api = BackendApi(url)
    user = api.user()

    # the catalog flow: create the model record, PUT the file to the presigned URL it returns
    model = api.model(user, name="e2e-cube", content=scene.read_bytes())

    server = api.server(user, tasks_limit=2, name="e2e-node")
    job = api.render_job(
        user, model["id"], name="e2e-cube", frame_start=1, frame_end=4, frames_per_task=2,
        device="CPU", engine="CYCLES", samples=4, resolution_x=64, resolution_y=64,
    )  # fmt: skip

    agent_log = tmp_path / "agent.log"
    agent = start_agent(url, server["token"], tmp_path / "work", agent_log)
    try:
        wait_until(
            lambda: api.job(user, job["id"])["status"] in {"SUCCEEDED", "FAILED", "CANCELLED"},
            timeout=300,
            what="job did not finish",
            details=lambda: f"{api.job(user, job['id'])}\n--- agent ---\n{agent_log.read_text()[-4000:]}",
        )
    finally:
        agent.send_signal(signal.SIGTERM)
        try:
            agent.wait(60)
        except subprocess.TimeoutExpired:
            agent.kill()

    done = api.job(user, job["id"])
    details = f"{done}\n--- agent ---\n{agent_log.read_text()[-4000:]}\n--- backend ---\n{logs(backend_container)}"
    assert done["status"] == "SUCCEEDED", details
    assert done["progress"] == 1.0

    prefix = f"{job['user_id']}/renders/{job['id']}/"
    client = s3.client()
    objects = sorted(o.object_name for o in client.list_objects(s3.bucket, prefix=prefix, recursive=True))
    assert objects == [f"{prefix}frame_{frame:04d}.png" for frame in range(1, 5)], details
    for name in objects:
        assert client.get_object(s3.bucket, name).read(8) == PNG_SIGNATURE

    render = api.get(user, f"/3d/renders/{done['result']['render_id']}")
    assert render["job_id"] == job["id"] and render["path"] == prefix and render["name"] == "e2e-cube"

    log = agent_log.read_text()
    assert "tasks_limit=2" in log  # slots come from the server in the backend
    started = [line for line in log.splitlines() if "starting container:" in line]
    assert len(started) == 2
    assert all("--network none" in line and "--read-only" in line for line in started)  # sandboxed
    assert not any("--gpus" in line for line in started)  # device=CPU: requirements.gpu is false
    assert agent.returncode == 0
