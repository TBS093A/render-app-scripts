#!/usr/bin/env bash
# Installs (or upgrades) the xgpu node agent as a systemd service. Run as root from a checkout:
#
#   sudo deploy/install.sh                          # install / upgrade, start when configured
#   sudo deploy/install.sh --token <server token> --backend https://api.example.com
#   sudo deploy/install.sh --binary ./xgpu-agent-linux-amd64   # a release binary instead of a build
#
# Layout: the static binary in /opt/xgpu-agent/bin, settings in /etc/xgpu-agent/agent.env (mode 640),
# attempt directories in /var/lib/xgpu-agent, service user xgpu-agent (member of the docker group).
set -euo pipefail

PREFIX=/opt/xgpu-agent
CONFIG_DIR=/etc/xgpu-agent
ENV_FILE=$CONFIG_DIR/agent.env
UNIT=/etc/systemd/system/xgpu-agent.service
SERVICE_USER=xgpu-agent
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BINARY=""
TOKEN=""
BACKEND=""
START=1

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
log() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case $1 in
    --token) TOKEN=$2; shift 2 ;;
    --backend) BACKEND=$2; shift 2 ;;
    --binary) BINARY=$2; shift 2 ;;
    --no-start) START=0; shift ;;
    -h|--help) usage ;;
    *) usage 1 ;;
  esac
done

[[ $EUID -eq 0 ]] || die "run as root (sudo $0)"
command -v systemctl >/dev/null || die "systemd is required"
command -v docker >/dev/null || die "docker is required (https://docs.docker.com/engine/install/)"

if command -v nvidia-smi >/dev/null; then
  if ! docker info --format '{{json .Runtimes}}' | grep -q nvidia; then
    log "warning: NVIDIA GPU found but docker has no nvidia runtime; install the NVIDIA Container Toolkit (see README)"
  fi
else
  log "no nvidia-smi: the node will run CPU jobs only (XGPU_GPUS=auto)"
fi

log "service user $SERVICE_USER"
if ! id "$SERVICE_USER" >/dev/null 2>&1; then
  useradd --system --home-dir /var/lib/xgpu-agent --no-create-home --shell /usr/sbin/nologin "$SERVICE_USER"
fi
usermod -aG docker "$SERVICE_USER"

log "agent binary $PREFIX/bin/xgpu-agent"
if [[ -z $BINARY ]]; then  # build the static binary: with a local Go, else in the golang image
  BINARY=$(mktemp)
  trap 'rm -f "$BINARY"' EXIT
  VERSION=$(git -C "$SRC" describe --tags --always 2>/dev/null || echo dev)
  if command -v go >/dev/null; then
    (cd "$SRC/agent" && CGO_ENABLED=0 go build -trimpath -ldflags "-s -w -X main.version=$VERSION" -o "$BINARY" ./cmd/xgpu-agent)
  else
    docker run --rm -e CGO_ENABLED=0 -e GOFLAGS=-buildvcs=false -v "$SRC/agent:/src:ro" -v "$(dirname "$BINARY"):/out" -w /src \
      golang:1.25 go build -trimpath -ldflags "-s -w -X main.version=$VERSION" -o "/out/$(basename "$BINARY")" ./cmd/xgpu-agent
  fi
fi
"$BINARY" --version >/dev/null || die "$BINARY is not a working xgpu-agent binary"
install -d -m 0755 "$PREFIX/bin"
install -m 0755 "$BINARY" "$PREFIX/bin/xgpu-agent.new"
mv -f "$PREFIX/bin/xgpu-agent.new" "$PREFIX/bin/xgpu-agent"  # atomic: a running agent keeps its file

log "settings $ENV_FILE"
install -d -m 0750 -o root -g "$SERVICE_USER" "$CONFIG_DIR"
if [[ ! -f $ENV_FILE ]]; then
  install -m 0640 -o root -g "$SERVICE_USER" "$SRC/.env.example" "$ENV_FILE"
fi
set_var() {  # set_var NAME VALUE: replace or append NAME=VALUE in the env file
  local tmp
  tmp=$(mktemp)
  grep -v "^$1=" "$ENV_FILE" > "$tmp" || true
  printf '%s=%s\n' "$1" "$2" >> "$tmp"
  install -m 0640 -o root -g "$SERVICE_USER" "$tmp" "$ENV_FILE"
  rm -f "$tmp"
}
[[ -n $TOKEN ]] && set_var XGPU_SERVER_TOKEN "$TOKEN"
[[ -n $BACKEND ]] && set_var XGPU_BACKEND_URL "$BACKEND"

log "systemd unit $UNIT"
install -m 0644 "$SRC/deploy/xgpu-agent.service" "$UNIT"
systemctl daemon-reload
systemctl enable xgpu-agent.service >/dev/null

if grep -qE '^XGPU_SERVER_TOKEN=.+' "$ENV_FILE"; then
  if [[ $START -eq 1 ]]; then
    log "starting xgpu-agent"
    systemctl restart xgpu-agent.service
    systemctl --no-pager --lines=5 status xgpu-agent.service || true
  fi
else
  log "set XGPU_BACKEND_URL and XGPU_SERVER_TOKEN in $ENV_FILE, then: systemctl start xgpu-agent"
fi
