"""A real render and its video, end to end, with nothing faked:

    PostgreSQL + MinIO + backend image (feat/platform-core, XGPU_STORAGE_BACKEND=minio) in docker,
    the agent CLI (`python -m xgpu_agent`) with the real docker runner, the headless Blender and the
    ffmpeg images, a generated .blend, Cycles and x264 on the CPU (works on hosts without NVIDIA).

Checks: render job SUCCEEDED, every frame in MinIO under the job's prefix, a ThreeDRender record;
then a video-encode job of that render puts an MP4 into the render's video/ folder.
Run with `pytest -m e2e` after building images/blender and images/ffmpeg (see README).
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
FFMPEG_IMAGE = os.getenv("XGPU_E2E_FFMPEG_IMAGE", "xgpu-ffmpeg:6.1")
BACKEND_IMAGE = "xgpu-backend:e2e"
SCENE_SCRIPT = Path(__file__).with_name("make_scene.py")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    require_docker()
    source = backend_source(tmp_path_factory.mktemp("backend-src"))
    for image, folder in ((BLENDER_IMAGE, "blender"), (FFMPEG_IMAGE, "ffmpeg")):
        if docker("image", "inspect", image, check=False).returncode != 0:
            pytest.skip(f"{image} is missing: docker build -t {image} images/{folder}")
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
            XGPU_FFMPEG_IMAGE=FFMPEG_IMAGE,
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
        "XGPU_CAPABILITIES": "blender-render,video-encode",
        "XGPU_SITE": "e2e",
        "XGPU_WORK_DIR": str(work_dir),
        "XGPU_LOG_FLUSH_SECONDS": "0.5",
    }
    with log_path.open("w") as log:
        return subprocess.Popen([sys.executable, "-m", "xgpu_agent"], env=env, stdout=log, stderr=subprocess.STDOUT)


def wait_for_job(api: BackendApi, user: dict, job: dict, agent_log: Path) -> dict:
    wait_until(
        lambda: api.job(user, job["id"])["status"] in TERMINAL,
        timeout=300,
        what=f"{job['workload_type']} job did not finish",
        details=lambda: f"{api.job(user, job['id'])}\n--- agent ---\n{agent_log.read_text()[-4000:]}",
    )
    return api.job(user, job["id"])


def test_blender_render_then_video_on_cpu_into_minio(stack, scene, tmp_path):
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
        done = wait_for_job(api, user, job, agent_log)
        video_job = None
        if done["status"] == "SUCCEEDED":
            render_id = done["result"]["render_id"]
            video_job = api.submit(user, "video-encode", render_id=render_id, device="CPU", fps=12, quality=28)
            video_done = wait_for_job(api, user, video_job, agent_log)
    finally:
        agent.send_signal(signal.SIGTERM)
        try:
            agent.wait(60)
        except subprocess.TimeoutExpired:
            agent.kill()

    details = f"{done}\n--- agent ---\n{agent_log.read_text()[-4000:]}\n--- backend ---\n{logs(backend_container)}"
    assert done["status"] == "SUCCEEDED", details
    assert done["progress"] == 1.0

    prefix = f"{job['user_id']}/renders/{job['id']}/"
    client = s3.client()
    objects = sorted(o.object_name for o in client.list_objects(s3.bucket, prefix=prefix, recursive=True))
    frames = [f"{prefix}frame_{frame:04d}.png" for frame in range(1, 5)]
    assert objects == [*frames, f"{prefix}video/video.mp4"], details
    for name in frames:
        assert client.get_object(s3.bucket, name).read(8) == PNG_SIGNATURE

    render = api.get(user, f"/3d/renders/{done['result']['render_id']}")
    assert render["job_id"] == job["id"] and render["path"] == prefix and render["name"] == "e2e-cube"

    # the video of the render: one MP4 in the render's video/ folder, next to the frames
    assert video_done["status"] == "SUCCEEDED", f"{video_done}\n{details}"
    video_key = f"{prefix}video/video.mp4"
    assert video_done["result"] == {"render_id": render["id"], "video": video_key, "frames": 4}
    head = client.get_object(s3.bucket, video_key).read(12)
    assert head[4:8] == b"ftyp", head  # ISO base media (MP4) header

    log = agent_log.read_text()
    assert "tasks_limit=2" in log  # slots come from the server in the backend
    started = [line for line in log.splitlines() if "starting container:" in line]
    assert len(started) == 3  # two render chunks, one encode
    assert sum(FFMPEG_IMAGE in line for line in started) == 1
    assert all("--network none" in line and "--read-only" in line for line in started)  # sandboxed
    assert not any("--gpus" in line for line in started)  # device=CPU: requirements.gpu is false
    assert agent.returncode == 0
