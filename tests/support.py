"""Shared helpers of the integration and e2e suites: docker services, the backend's settings and its API."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parents[1]
# A checkout of render-app-backend; the tests take its application_v2 at BACKEND_REF (a committed state, so
# work in progress in that checkout does not break them), or the files as they are with BACKEND_REF=worktree.
BACKEND_REPO = Path(os.getenv("XGPU_IT_BACKEND_REPO") or REPO.parent / "render-app-backend--platform-core")
BACKEND_REF = os.getenv("XGPU_IT_BACKEND_REF", "feat/platform-core")
POSTGRES_IMAGE = "postgres:16"
# MinIO no longer publishes images on Docker Hub / quay.io; Chainguard's build of the same server.
MINIO_IMAGE = "chainguard/minio@sha256:7cba7a29c46ea160cf4680fec4071732fb46837c2ef403bd322cd8ed8a7c2589"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until(check: Callable[[], bool], *, timeout: float, what: str, details: Callable[[], str] = str) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            if check():
                return
        except (httpx.TransportError, OSError):
            pass
        if time.monotonic() > deadline:
            pytest.fail(f"{what} (after {timeout:.0f}s)\n{details()}")
        time.sleep(0.3)


def require_docker() -> None:
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker is not available")


def backend_source(dest: Path) -> Path:
    """application_v2 of the backend at BACKEND_REF, exported into ``dest`` (skips when it is not there)."""
    if BACKEND_REF == "worktree":
        source = BACKEND_REPO / "application_v2"
    else:
        archive = subprocess.run(
            ["git", "-C", str(BACKEND_REPO), "archive", "--format=tar", BACKEND_REF, "application_v2"],
            capture_output=True,
        )
        if archive.returncode != 0:
            pytest.skip(f"backend {BACKEND_REF} not found in {BACKEND_REPO}: {archive.stderr.decode().strip()}")
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)
        source = dest / "application_v2"
    if not (source / "xgpu" / "agent" / "api.py").exists():
        pytest.skip(f"no backend with the agent protocol in {source} (see XGPU_IT_BACKEND_REPO / _REF)")
    return source


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True)


@contextmanager
def container(prefix: str, *run_args: str) -> Iterator[str]:
    """``docker run -d`` with a unique name, removed on exit (with its logs printed on failure)."""
    name = f"{prefix}-{uuid.uuid4().hex[:8]}"
    docker("run", "-d", "--name", name, *run_args)
    try:
        yield name
    finally:
        docker("rm", "-f", name, check=False)


def logs(name: str, tail: int = 80) -> str:
    result = docker("logs", "--tail", str(tail), name, check=False)
    return result.stdout + result.stderr


@contextmanager
def postgres() -> Iterator[str]:
    port = free_port()
    env = ["-e", "POSTGRES_USER=xgpu", "-e", "POSTGRES_PASSWORD=xgpu", "-e", "POSTGRES_DB=xgpu"]
    with container("xgpu-test-pg", "-p", f"127.0.0.1:{port}:5432", *env, POSTGRES_IMAGE) as name:
        # TCP answers only after the init phase restarts the server
        probe = ["exec", name, "psql", "-U", "xgpu", "-h", "127.0.0.1", "-d", "xgpu", "-c", "select 1"]
        wait_until(lambda: docker(*probe, check=False).returncode == 0, timeout=90, what="postgres did not start")
        yield f"postgresql://xgpu:xgpu@127.0.0.1:{port}/xgpu"


@dataclass(frozen=True)
class Minio:
    endpoint: str  # host:port
    access_key: str
    secret_key: str
    bucket: str = "xgpu"

    def client(self):
        from minio import Minio as Client

        return Client(self.endpoint, access_key=self.access_key, secret_key=self.secret_key, secure=False)


@contextmanager
def minio() -> Iterator[Minio]:
    port = free_port()
    server = Minio(endpoint=f"127.0.0.1:{port}", access_key="xgpu-admin", secret_key="xgpu-admin-secret")
    env = ["-e", f"MINIO_ROOT_USER={server.access_key}", "-e", f"MINIO_ROOT_PASSWORD={server.secret_key}"]
    with container("xgpu-test-minio", "-p", f"127.0.0.1:{port}:9000", *env, MINIO_IMAGE, "server", "/tmp/data") as name:
        url = f"http://{server.endpoint}/minio/health/ready"
        wait_until(lambda: httpx.get(url, timeout=1).status_code == 200, timeout=60, what="minio did not start",
                   details=lambda: logs(name))  # fmt: skip
        yield server


def backend_env(database_url: str, **overrides: str) -> dict[str, str]:
    """Backend settings for tests: scheduler running, short leases (heartbeat every 2 s), in-memory events."""
    return {
        "DATABASE_URL": database_url,
        "SECRET_KEY": "test-secret",
        "XGPU_EVENT_BUS": "memory",
        "XGPU_AUTO_MIGRATE": "true",
        "XGPU_BACKGROUND_LOOPS": "true",
        "XGPU_SCHEDULER_INTERVAL": "0.2",
        "XGPU_LEASE_SECONDS": "8",
        "XGPU_HEARTBEAT_TIMEOUT": "30",
        **overrides,
    }


def wait_for_backend(url: str, *, alive: Callable[[], bool], details: Callable[[], str]) -> None:
    def ready() -> bool:
        if not alive():
            pytest.fail(f"backend exited:\n{details()}")
        return httpx.get(f"{url}/openapi.json", timeout=1).status_code == 200

    wait_until(ready, timeout=90, what="backend did not start", details=details)


class BackendApi:
    """The user-facing calls a test needs (the agent side goes through xgpu_agent itself)."""

    def __init__(self, url: str) -> None:
        self.http = httpx.Client(base_url=url, timeout=10)

    def _ok(self, response: httpx.Response, status: int = 200) -> dict:
        assert response.status_code == status, response.text
        return response.json()

    def user(self) -> dict:
        login = f"u{uuid.uuid4().hex[:10]}"
        body = {"login": login, "email": f"{login}@example.com", "password": "secret-pw-1"}
        self._ok(self.http.post("/register", json=body))
        token = self._ok(self.http.post("/token", data={"username": login, "password": "secret-pw-1"}))
        return {"Authorization": f"Bearer {token['access_token']}"}

    def model(self, user: dict, name: str = "scene", content: bytes | None = None) -> dict:
        """Creates a .blend model; with ``content``, uploads it to the returned presigned PUT URL."""
        model = self._ok(
            self.http.post("/3d/models", json={"name": name, "extension": "blend", "size": "1"}, headers=user)
        )
        if content is not None:
            httpx.put(model["upload_url"], content=content, timeout=60).raise_for_status()
        return model

    def server(self, user: dict, tasks_limit: int, name: str = "test-node") -> dict:
        """The answer carries the server token; it is the only time the backend shows it."""
        body = {"name": name, "type": "RENDER", "description": "test", "is_shared": False, "tasks_limit": tasks_limit}
        return self._ok(self.http.post("/servers", json=body, headers=user))

    def update_server(self, user: dict, server_id: int, **changes) -> dict:
        return self._ok(self.http.put(f"/servers/{server_id}", json=changes, headers=user))

    def submit(self, user: dict, workload_type: str, **params) -> dict:
        body = {"workload_type": workload_type, "params": params}
        return self._ok(self.http.post("/jobs", json=body, headers=user), 201)

    def render_job(self, user: dict, model_id: int, **params) -> dict:
        return self.submit(user, "blender-render", model_id=model_id, **params)

    def job(self, user: dict, job_id: str) -> dict:
        return self._ok(self.http.get(f"/jobs/{job_id}", headers=user))

    def cancel(self, user: dict, job_id: str) -> dict:
        return self._ok(self.http.post(f"/jobs/{job_id}/cancel", headers=user))

    def get(self, user: dict, path: str) -> dict:
        return self._ok(self.http.get(path, headers=user))
