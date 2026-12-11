# Render Scripts

## xgpu node agent (`agent/`, Go)

The agent turns a machine with an NVIDIA GPU into a worker of the render-app backend (xgpu platform,
`application_v2`). It is one static Go binary without dependencies (no cgo, nothing but the Go
standard library), built for `linux/amd64` and `linux/arm64`. It replaced the earlier Python
agent (`xgpu_agent/`, removed; see the git history) one to one: same protocol, settings, sandbox
and behaviour.

How it works:

1. On start it sends `PUT /agent/v1/self` with the GPUs (`nvidia-smi`; memory in MiB, the scheduler
   filters on it), CPU and RAM (`/proc`), and `capabilities`, `site`, `labels` from the configuration.
2. It sends `POST /agent/v1/heartbeat` every `heartbeat_interval_seconds` (from the backend's answer)
   with the attempts it holds and live metrics. Work is pulled, so the node can sit behind NAT and needs
   no open ports.
3. For each assignment it reports `RUNNING`, downloads `inputs` (presigned GET) into the attempt's
   directory, runs `<image> <command>` in a sandboxed container (see [Container sandbox](#container-sandbox))
   with that directory mounted at `/work`, sends log lines and progress (computed from
   `progress.pattern`) about once per second, uploads every file from `outputs.local_dir` through the
   presigned POST (key = `prefix` + file path), and finishes with `SUCCEEDED` or `FAILED` (exit code
   plus the last log lines).
4. When the heartbeat lists an attempt in `cancel`, or an event answer says `stop: true`, it stops the
   container and reports nothing more (the backend already ended the attempt).
5. At most `tasks_limit` attempts run at the same time. The limit is the server's setting in the
   backend: the agent reads it from the `PUT /self` answer and from every heartbeat, so a change by the
   owner (`PUT /servers/{id}`) applies without a restart (lowering it never stops running attempts).
   Extra assignments wait in a local queue and their leases are still renewed.
6. On SIGTERM/SIGINT it stops running containers and reports them `FAILED` ("agent shut down"), so the
   backend retries them right away instead of waiting for the lease to expire. On start it removes
   containers left behind by a previous run (label `xgpu.agent=1`).

### Requirements

- Linux with systemd and Docker Engine (to build from a checkout: Go 1.25, or docker alone)
- For GPU work: the NVIDIA driver and the NVIDIA Container Toolkit (below). Without a GPU the node
  still runs CPU jobs (`device=CPU`); the agent then starts containers without `--gpus`.

### NVIDIA Container Toolkit

Docker needs the toolkit to give containers a GPU (`docker run --gpus ...`). With the driver installed
(`nvidia-smi` works), on Debian/Ubuntu:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
```

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
```

```bash
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
```

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

Check it (Fedora/RHEL and others: see NVIDIA's "Installing the NVIDIA Container Toolkit" guide):

```bash
docker run --rm --gpus all ubuntu:24.04 nvidia-smi
```

The Blender image asks for the `compute,utility,graphics` driver capabilities: CUDA, `nvidia-smi` and
OptiX (`libnvoptix`), so `device=OPTIX` and `device=CUDA` both work.

### Installation (systemd service)

Register the node in the backend (as its owner) and keep the `token` from the answer:

```bash
curl -s -X POST "$BACKEND/servers" -H "Authorization: Bearer $USER_TOKEN" -H 'Content-Type: application/json' \
  -d '{"name": "rtx-01", "type": "RENDER", "description": "workstation", "is_shared": false, "tasks_limit": 1}'
```

Then, from a checkout of this repository:

```bash
sudo deploy/install.sh --backend https://api.example.com --token "$SERVER_TOKEN"
```

The script creates the `xgpu-agent` system user (member of the `docker` group), builds the agent
(with a local Go, else in the `golang` image) or takes a release binary (`--binary
xgpu-agent-linux-amd64`, from the `agent-v*` GitHub releases), installs it as
`/opt/xgpu-agent/bin/xgpu-agent`, writes the settings to `/etc/xgpu-agent/agent.env` (readable
by root and the service only), installs [`deploy/xgpu-agent.service`](deploy/xgpu-agent.service) and
starts it. Running it again upgrades the agent and keeps the settings. Other settings go into the env
file, followed by `sudo systemctl restart xgpu-agent`. Logs: `journalctl -u xgpu-agent -f`.

Membership of the `docker` group is equivalent to root on that machine; the service is otherwise
locked down (`ProtectSystem=strict`, `NoNewPrivileges`, its only writable directory is
`/var/lib/xgpu-agent`).

To run it by hand instead (development):

```bash
(cd agent && go build -o xgpu-agent ./cmd/xgpu-agent) && set -a && . ./.env && set +a && agent/xgpu-agent
```

### Blender image

[`images/blender/Dockerfile`](images/blender/Dockerfile) packages the official Blender 4.2 LTS Linux
build (download.blender.org, SHA-256 checked) for headless rendering: `blender` in `PATH`, no
entrypoint, user `blender` (uid 10001), `HOME=/tmp`, no GUI. The backend runs it through
`XGPU_BLENDER_IMAGE`.

```bash
docker build -t xgpu-blender:4.2.23 images/blender
```

Push it to a registry the nodes can pull from, and set `XGPU_BLENDER_IMAGE` in the backend to that
name. Another 4.2.x needs `--build-arg BLENDER_VERSION=... --build-arg BLENDER_SHA256=...` (the sums are
in `https://download.blender.org/release/Blender4.2/blender-<version>.sha256`).

### ffmpeg image

[`images/ffmpeg/Dockerfile`](images/ffmpeg/Dockerfile) is Ubuntu 24.04's ffmpeg 6.1 (libx264, libx265,
NVENC through the host driver) for the `video-encode` workload: no entrypoint, user `ffmpeg`
(uid 10001), driver capabilities `video,utility`. The backend runs it through `XGPU_FFMPEG_IMAGE`.

```bash
docker build -t xgpu-ffmpeg:6.1 images/ffmpeg
```

Nodes that should encode videos list it in `XGPU_CAPABILITIES` (`blender-render,video-encode`).

### glTF preview image (Rust, wgpu)

[`images/gltf-preview`](images/gltf-preview) is a small Rust renderer on wgpu (Vulkan) for the
`gltf-preview` workload: turntable thumbnails and product shots of `.glb` / `.gltf` models,
next to Blender. It loads the default scene, uses the base colour and texture of each material
with studio lighting and 4x MSAA, and frames the bounding box at one distance for all views.
It writes `view_0001.png` … (view 1 faces +Z, the camera orbits the up axis) and prints
`view N/M`, which the agent turns into progress. With `--gpus` it renders on the NVIDIA Vulkan
driver (`NVIDIA_DRIVER_CAPABILITIES=graphics,utility`); without a GPU it falls back to Mesa
lavapipe on the CPU, about a second for a small model. User `preview` (uid 10001), no entrypoint.
The backend runs it through `XGPU_GLTF_PREVIEW_IMAGE`.

```bash
docker build -t xgpu-gltf-preview:0.1.0 images/gltf-preview
docker run --rm -v "$PWD/images/gltf-preview/tests/fixtures:/work/in:ro" -v /tmp/out:/work/out \
  xgpu-gltf-preview:0.1.0 gltf-preview --input /work/in/scene.gltf --output-dir /work/out --views 8
```

Options: `--views`, `--width`, `--height`, `--background` (`#rrggbb` or `transparent`),
`--elevation` and `--fov` in degrees. Nodes list it in `XGPU_CAPABILITIES`
(`...,gltf-preview`); CPU-only nodes can take it too. Tests: `cargo test` in
`images/gltf-preview` (the render test runs when a Vulkan driver, e.g. `mesa-vulkan-drivers`, is
installed; CI sets `REQUIRE_ADAPTER=1` so it cannot be skipped there).

### Inference image

[`images/inference/Dockerfile`](images/inference/Dockerfile) is PyTorch 2.5 (CUDA 12.4) with
Hugging Face `transformers`, `diffusers`, `peft` (+ `bitsandbytes` for QLoRA) and ffmpeg (audio decoding), for the `batch-inference`,
`image-generation` and `lora-finetune` workloads. It has no entrypoint and runs as user `inference` (uid 10001). Every cache lives under `/tmp`, because the
sandbox's root filesystem is read-only, and the hub runs offline: the agent downloads the model
and the files into `/work/in`. The backend runs it through `XGPU_INFERENCE_IMAGE`.

```bash
docker build -t xgpu-inference:3 images/inference
```

Nodes list them in `XGPU_CAPABILITIES` (`...,batch-inference,image-generation,lora-finetune`). A job with `device`
`CPU` needs no GPU.

### Python of AI jobs on a native node (no Docker)

A native agent (`XGPU_RUNNER=native`, e.g. the desktop app on Windows) has no inference image,
so it builds what the image would bring. The assignment's `python` names the Python version (the
job's choice from the backend's `XGPU_PYTHON_VERSIONS`), torch and the packages. The agent runs
[uv](https://github.com/astral-sh/uv) to install a standalone CPython of that version (never the
host's python, nor the Windows Store alias), create a venv and install torch, then runs the
script with that venv's interpreter. Torch comes as CUDA 12.4 wheels when the node may use GPUs and
`nvidia-smi` is present (they still cover Maxwell, sm_50), otherwise as CPU wheels.

- Venvs live in `<XGPU_WORK_DIR>/python/envs/<py version>-<hash>`, one per distinct runtime. They
  are kept and reused; delete the folder to rebuild. CPython builds and uv's download cache are
  next to them.
- The first job of a runtime downloads a few GB (torch with CUDA). Its output is the attempt's log,
  and later jobs start at once.
- uv is the one in `XGPU_NATIVE_TOOLS` (`uv=...`) or PATH, otherwise uv `0.13.14` is downloaded
  from its GitHub release and checked against a pinned SHA-256.
- Because the agent builds Python itself, a native node offers the AI workloads
  (`batch-inference`, `inference-server`, ...) without a host Python.

### Container sandbox

Attempts run untrusted workloads, so each container gets the same sandbox, built in one place
(`agent/internal/sandbox`):

- `--network none`: the agent moves inputs and outputs, the container needs no network
- `--read-only` root filesystem; writable are only `/work` (the attempt directory) and a tmpfs `/tmp`
- a non-root user, `--cap-drop ALL`, `--security-opt no-new-privileges`
- `--cpus` and `--memory` per slot: the host's CPUs and RAM (minus 1 CPU and 1 GiB for the system)
  divided by the backend's `tasks_limit` when the container starts, and `--pids-limit`
- `--gpus` only when the task needs a GPU (`requirements.gpu` of the assignment) and the node has GPU
  access (`XGPU_GPUS=auto`: an NVIDIA GPU is present); a GPU task on a node without GPU access fails
  at once with a clear error instead of rendering on the wrong device

The container user is the agent's own user when the agent is not root (the service runs as
`xgpu-agent`), so the attempt files stay readable and removable by the agent. A root agent runs
containers as 10001:10001 (the image user) and hands the attempt directory over to it first.

### Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `XGPU_BACKEND_URL` | required | Backend base URL, e.g. `https://api.example.com` |
| `XGPU_SERVER_TOKEN` | required | Server token returned by `POST /servers` |
| `XGPU_CAPABILITIES` | `blender-render` | Comma-separated workload types this node runs (`blender-render`, `video-encode`) |
| `XGPU_SITE` | backend keeps its value (`default`) | Site name; gangs (multi-node jobs) are placed on one site |
| `XGPU_LABELS` | none | `key=value,key=value` labels for the scheduler |
| `XGPU_ADDRESS` | none | This node's address on the site overlay (e.g. its WireGuard IP); without it the node never joins a multi-node gang |
| `XGPU_GANG_NETWORK` | `host` | Docker network of multi-node gang containers (`pytorch-ddp`): the ranks reach each other over it |
| `XGPU_GANG_SHM_SIZE` | `1g` | `--shm-size` of gang containers (NCCL between the GPUs of one rank) |
| `XGPU_NCCL_SOCKET_IFNAME` | none | NIC of the site overlay (e.g. `wg0`): set as `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` in gang containers |
| `XGPU_ALLOW_INTERNET` | `false` | Take attempts with network mode `internet` (the `ci-runner` workload); refused otherwise |
| `XGPU_INTERNET_NETWORK` | `bridge` | Docker network of internet attempts |
| `XGPU_INTERNET_USER` | `1001:1001` | uid:gid of internet attempts (the actions-runner user, never root) |
| `XGPU_SYNC_SECONDS` | `60` | How often `outputs.sync_dirs` (training checkpoints) are uploaded while a container runs |
| `XGPU_SYNC_SETTLE_SECONDS` | `5` | A file is synced only this long after its last change (write checkpoints to a temporary name, then rename) |
| `XGPU_WORK_DIR` | `/var/lib/xgpu-agent` | Per-attempt directories (`attempt-<id>/work` is mounted at `/work`) |
| `XGPU_GPUS` | `auto` | `auto` (all GPUs if the host has any, else none), `none`, `all` or a `--gpus` value like `"device=0"` |
| `XGPU_CONTAINER_USER` | `auto` | `uid[:gid]` of the containers; `auto`: the agent's user, or 10001 when the agent is root |
| `XGPU_CONTAINER_NETWORK` | `none` | Docker network of the containers; change only for workloads that need one |
| `XGPU_SLOT_CPUS` | host CPUs / slots | `--cpus` per container |
| `XGPU_SLOT_MEMORY_MB` | host RAM / slots | `--memory` per container, MiB (no extra swap) |
| `XGPU_PIDS_LIMIT` | `4096` | `--pids-limit` per container |
| `XGPU_DOCKER_BIN` | `docker` | Docker CLI to use |
| `XGPU_DOCKER_EXTRA_ARGS` | none | Extra `docker run` arguments, e.g. `--shm-size 8g` |
| `XGPU_LOG_FLUSH_SECONDS` | `1.0` | How often log lines and progress are sent |
| `XGPU_KEEP_WORK_DIRS` | `false` | Keep attempt directories after they finish (debugging) |
| `XGPU_LOG_LEVEL` | `INFO` | Agent log level |

### Multi-node gangs (pytorch-ddp)

A gang is one job whose ranks start together on several nodes of one site. Every rank must reach
rank 0 directly, which the sandbox without network cannot do. So the operator connects the nodes
of a site with an overlay (WireGuard or headscale), and each agent announces its overlay IP with
`XGPU_ADDRESS`. Only nodes with an address are placed in a gang. Their containers run on
`XGPU_GANG_NETWORK` (the host network) with a bigger `/dev/shm`. Single-node attempts keep the
sandbox.

While a gang trains, rank 0's agent uploads new checkpoint files every `XGPU_SYNC_SECONDS`.
When a node is lost, the backend restarts the whole gang, and the new attempts download those
checkpoints into `XGPU_RESUME_DIR`.


### GitHub Actions runners (ci-runner)

The `ci-runner` workload runs a GitHub Actions just-in-time runner for one workflow job. It needs
GitHub and package downloads, and the runner writes to its own home directory. So its attempts
(network mode `internet`) run on `XGPU_INTERNET_NETWORK`, with a writable root and as
`XGPU_INTERNET_USER`. All capabilities are still dropped and `no-new-privileges` still applies, so
`sudo` and Docker-in-Docker steps do not work.

A node takes these attempts only when its operator opts in with both `XGPU_CAPABILITIES=...,ci-runner`
and `XGPU_ALLOW_INTERNET=true`. Without the second one, the agent fails the attempt before it starts.
The workflow job's code then runs on the node with internet access, so allow it only on nodes
that run your own repositories' jobs.

### Inference endpoint replicas (relay)

A replica of an inference endpoint (workload `inference-server`) is one long-running attempt
whose assignment carries `relay: {"requests", "responses"}`. The container keeps the sandbox
without network, and the agent moves the traffic. While the container runs, the agent:
- long-polls the endpoint's requests (`POST /agent/v1/attempts/{id}/requests`);
- writes each request as `<id>.json` into the requests folder, at most 4 waiting at a time, so
  the other replicas of a busy endpoint get the rest;
- sends back the `<id>.json` answers the container renames into the responses folder;
- streams tokens (SSE): every complete line the container appends to `<id>.chunks.jsonl` in the
  responses folder (`{"tokens": [...], "done": bool, "error": "..."}`) goes to
  `POST /agent/v1/attempts/{id}/chunks` (at most 256 tokens a call), always before the request's
  final answer; the file is removed after its `done` line;
- passes client disconnects on: for each id in `cancelled_request_ids` (claim and chunk answers)
  whose request the container still has, it writes an `<id>.cancel` marker into the requests folder.
An answer the backend refuses, e.g. one larger than 4 MiB, is sent as an error instead. The
replica ends when the backend cancels it (scale down) or the container exits.

### Secrets

An assignment may name project secrets in `secret_refs` (names only). Just before the container
starts, the agent resolves them with `POST /agent/v1/attempts/{id}/secrets` and passes each as an
environment variable named after it (`hf-token` → `HF_TOKEN`). The values never appear on the
`docker run` command line or in the agent's log: docker gets `-e HF_TOKEN` and reads the value from
its own environment. A secret that cannot be resolved, or whose name would override a platform
variable (`XGPU_*`, `TRACEPARENT`), fails the attempt before the container starts.

### Code layout

Go packages under `agent/internal/`:

| Package | Role |
| --- | --- |
| `protocol` | The whole wire protocol (messages, defaults, limits, HTTP client) |
| `progress` | Pure: log line → progress, batching of log lines into events |
| `attempt` | Pure: attempt state machine, container/host path mapping |
| `slots` | Pure: the backend's `tasks_limit`, local queue, heartbeat `cancel` handling |
| `sandbox` | Pure: container sandbox and limits (`Policy`), the only place that builds `docker run` |
| `config` | Parsing of the `XGPU_*` variables |
| `runner` | I/O: containers through the docker CLI |
| `transfer` | I/O: presigned GET / POST (with a known length: S3 refuses chunked POSTs) / PUT |
| `workspace` | I/O: attempt directories (create, hand over to the container user, list outputs, remove) |
| `relay` | I/O: requests and answers of an inference endpoint replica |
| `sysinfo` | I/O: GPU / CPU / RAM inventory from `nvidia-smi` and `/proc`, host facts and metrics |
| `agent` | Orchestration: heartbeat loop (`agent.go`), execution of one attempt (`execution.go`) |
| `cmd/xgpu-agent` | Composition root: config → policy → adapters → agent |

### Tests (Go agent)

```bash
cd agent && go vet ./... && go test -race ./...
```

Unit tests cover every package; the agent runs against fakes of the backend, docker and storage
(the scenarios of the former Python suite). `internal/runner` runs `busybox` containers through the
real docker CLI and checks the sandbox (read-only root, no network, the container user); it skips
without docker. The workflow [`agent.yml`](.github/workflows/agent.yml) runs all of it and builds the
static binaries; a tag `agent-v<version>` publishes them as a GitHub release.

End to end, [`agent-e2e.yml`](.github/workflows/agent-e2e.yml) runs the agent binary against the
backend image (xgpu-backend `develop`, or any ref through a manual run), PostgreSQL and MinIO
on the runner's docker, with the Blender, ffmpeg and gltf-preview images built from `images/`.
[`agent/e2e/e2e_test.go`](agent/e2e/e2e_test.go) (build tag `e2e`) acts as a user:
- it uploads a `.blend` generated by [`make_scene.py`](agent/e2e/make_scene.py) and the glTF
  fixture;
- it renders four frames on the CPU in two chunks, encodes them to MP4 and renders three previews;
- it checks the files through the backend's presigned links, the catalog records, and that every
  container was sandboxed without a GPU.

It needs the stack the workflow starts, so it runs on CI only.

## Legacy render scripts (Jenkins)

This is repo for store **Render Scripts** used by **Jenkins** for decentralize render process on nodes (like straight forward invokeing on **Windows** / **Linux** machine) / containers (inside **K8S** pods)

### Configuration

Before start anything from this repo, you must install blender or use it as container in for e.g. **Jenkins**:

```groovy
pipeline {
[...]
    agent {
		kubernetes {
		    yaml """
apiVersion: v1
kind: Pod
metadata:
  name: jenkins-agent-blender-rendering
  namespace: default
spec:
  containers:
  - name: jenkins-agent-blender-rendering
    image: 00x097/blender:2.91
    command: ["/bin/bash", "-c"]
    args: ["sleep 999d"]
    tty: true
    volumeMounts:
    - mountPath: /home/blender-models
      name: blender-models
    - mountPath: /home/blender-renders
      name: blender-renders
  volumes:
  - name: blender-models
    persistentVolumeClaim:
      claimName: pvc-blender-models
  - name: blender-renders
    persistentVolumeClaim:
      claimName: pvc-blender-renders
            """
		}
	}
[...]
}
```

### Usage

For first, just display help doc with this command:

```bash
python ./render.py -h
```

It will show you every required parameter for start rendering process.

For run rendering process, just type following commands:

```bash
blender -b \
    ${BLENDER_MODELS_DIR}/${USER_ID}/${BLENDER_FILE_NAME} \
    --python ./render.py \
    --user-id ${USER_ID} \ 
    --render-path ${BLENDER_RENDERS_DIR}/${USER_ID}/${BLENDER_RENDER_NAME} \
    --callback-address ${BLENDER_RENDER_CALLBACK_ADDRESS_ENDPOINT} \
    --render-type ${BLENDER_RENDER_TYPE} \
    --render-device ${BLENDER_RENDER_DEVICE} \
    --transparent-background ${BLENDER_RENDER_TRANSPARENT_BACKGROUND} \
    --color-mode ${BLENDER_RENDER_COLOR_MODE} \
    --resolution-x ${BLENDER_RENDER_RESOLUTION_X} \
    --resolution-y ${BLENDER_RENDER_RESOLUTION_Y} \
    --custom-keyframe ${BLENDER_RENDER_CUSTOM_KEYFRAME} \
    --custom-camera ${BLENDER_RENDER_CUSTOM_CAMERA};
```
