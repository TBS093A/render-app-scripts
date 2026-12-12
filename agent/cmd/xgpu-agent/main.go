// Command xgpu-agent is the node agent: it registers the node with the xgpu backend, pulls
// attempts with heartbeats and runs each one in a sandboxed docker container. Settings come from
// XGPU_* environment variables (see README). Exit status: 0 stopped, 2 bad settings or a
// rejected server token.
package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/agent"
	"github.com/TBS093A/xgpu-agent/agent/internal/config"
	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
	"github.com/TBS093A/xgpu-agent/agent/internal/runner"
	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
	"github.com/TBS093A/xgpu-agent/agent/internal/sysinfo"
	"github.com/TBS093A/xgpu-agent/agent/internal/transfer"
	"github.com/TBS093A/xgpu-agent/agent/internal/usage"
)

// version is set at build time (-ldflags "-X main.version=...").
var version = "dev"

func main() {
	if len(os.Args) > 1 && (os.Args[1] == "--version" || os.Args[1] == "version") {
		fmt.Println("xgpu-agent", version)
		return
	}
	os.Exit(run())
}

func logLevel(name string) slog.Level {
	var level slog.Level
	if level.UnmarshalText([]byte(strings.ToUpper(strings.TrimSpace(name)))) != nil {
		return slog.LevelInfo
	}
	return level
}

func selectRunner(cfg config.Config, policy sandbox.Policy) (runner.Runner, string) {
	mode := cfg.Runner
	if mode == "auto" {
		if _, err := exec.LookPath(cfg.Docker); err == nil {
			mode = "docker"
		} else {
			mode = "native"
			slog.Warn("XGPU_RUNNER=auto found no Docker: workloads run as host processes without container isolation; set XGPU_RUNNER explicitly to silence this")
		}
	}
	if mode == "native" {
		native := runner.NewNative(policy, cfg.NativeTools)
		native.EnablePython(cfg.WorkDir)
		return native, "native"
	}
	return runner.NewDocker(policy, cfg.Docker), "docker"
}

func run() int {
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: logLevel(os.Getenv("XGPU_LOG_LEVEL"))})))
	cfg, err := config.FromEnv(os.Getenv)
	if err != nil {
		fmt.Fprintln(os.Stderr, "xgpu-agent:", err)
		return 2
	}
	policy, err := sandbox.BuildPolicy(cfg, sysinfo.HostFacts())
	if err != nil {
		fmt.Fprintln(os.Stderr, "xgpu-agent:", err)
		return 2
	}
	gpus := policy.GPUs
	if gpus == "" {
		gpus = "none"
	}
	execRunner, runnerMode := selectRunner(cfg, policy)
	if native, ok := execRunner.(*runner.Native); ok {
		kept, missing := native.SupportedCapabilities(cfg.Capabilities)
		for capability, reason := range missing {
			slog.Warn("capability not offered: its host tool is missing", "capability", capability, "reason", reason)
		}
		cfg.Capabilities = kept
	}
	slog.Info("xgpu-agent "+version, "runner", runnerMode, "user", policy.User, "gpus", gpus, "network", policy.Network,
		"read_only", policy.ReadOnly, "host_cpus", policy.HostCPUs, "host_memory_mb", policy.HostMemoryMB)
	if err := os.MkdirAll(cfg.WorkDir, 0o750); err != nil {
		fmt.Fprintln(os.Stderr, "xgpu-agent:", err)
		return 2
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	client := protocol.NewClient(cfg.BackendURL, cfg.ServerToken, 60*time.Second)
	metrics := &sysinfo.Metrics{}
	a := agent.New(cfg, client, execRunner, transfer.NewHTTP(), sysinfo.Inventory, metrics.Collect)
	a.Version, a.RunnerMode = version, runnerMode
	a.Usage = usage.NewSampler()
	if err := a.Run(ctx); err != nil {
		slog.Error(err.Error() + ": check XGPU_SERVER_TOKEN")
		return 2
	}
	return 0
}
