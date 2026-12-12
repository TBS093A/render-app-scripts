// Package runner runs attempt containers. Runner is the port; Docker uses the docker CLI. The
// command line itself (sandbox, limits, mounts) is built by sandbox.RunArgs.
package runner

import (
	"bufio"
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
	"github.com/TBS093A/xgpu-agent/agent/internal/usage"
)

// Handle is a started container.
type Handle interface {
	// Lines streams stdout and stderr lines; the channel closes when the container exits.
	Lines() <-chan string
	// Wait returns the exit code once the container ended.
	Wait() int
	// Stop stops the container (idempotent); Wait returns afterwards.
	Stop()
}

type Runner interface {
	// ContainerUser is the uid:gid containers run as; the attempt directory is handed to it.
	ContainerUser() *sandbox.User
	Start(ctx context.Context, spec sandbox.Spec) (Handle, error)
	// CleanupOrphans removes containers left behind by a previous agent process.
	CleanupOrphans(ctx context.Context)
}

type Docker struct {
	Policy      sandbox.Policy
	Binary      string
	StopTimeout time.Duration
}

func NewDocker(policy sandbox.Policy, binary string) *Docker {
	return &Docker{Policy: policy, Binary: binary, StopTimeout: 10 * time.Second}
}

func (d *Docker) ContainerUser() *sandbox.User { return d.Policy.User }

func (d *Docker) Start(ctx context.Context, spec sandbox.Spec) (Handle, error) {
	args, err := sandbox.RunArgs(spec, d.Policy)
	if err != nil {
		return nil, err
	}
	slog.Info("starting container", "command", d.Binary+" "+strings.Join(args, " "))
	cmd := exec.Command(d.Binary, args...) // not tied to ctx: Stop ends it with docker stop
	if len(spec.SecretEnv) > 0 {
		cmd.Env = append(os.Environ(), sandbox.SecretEnviron(spec)...) // read by -e NAME
	}
	reader, writer := io.Pipe()
	cmd.Stdout = writer
	cmd.Stderr = writer
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	h := &dockerHandle{docker: d, name: spec.Name, cmd: cmd, lines: make(chan string, 256), done: make(chan struct{})}
	go func() {
		err := cmd.Wait()
		h.code = exitCode(err)
		writer.Close()
		close(h.done)
	}()
	go h.read(reader)
	return h, nil
}

func exitCode(err error) int {
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return exit.ExitCode()
	}
	if err != nil {
		return -1
	}
	return 0
}

func (d *Docker) CleanupOrphans(ctx context.Context) {
	out, err := exec.CommandContext(ctx, d.Binary, "ps", "-aq", "--filter", "label="+sandbox.AgentLabel+"=1").Output()
	if err != nil {
		return
	}
	ids := strings.Fields(string(out))
	if len(ids) == 0 {
		return
	}
	slog.Warn("removing containers left by a previous agent run", "count", len(ids))
	_ = exec.CommandContext(ctx, d.Binary, append([]string{"rm", "-f"}, ids...)...).Run()
}

type dockerHandle struct {
	docker   *Docker
	name     string
	cmd      *exec.Cmd
	lines    chan string
	done     chan struct{}
	code     int
	stopOnce sync.Once
}

func (h *dockerHandle) read(r io.Reader) {
	defer close(h.lines)
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64<<10), 1<<20)
	for scanner.Scan() {
		h.lines <- strings.TrimRight(scanner.Text(), "\r")
	}
	_, _ = io.Copy(io.Discard, r) // a line over 1 MiB: drain, so the container is never blocked
}

func (h *dockerHandle) Lines() <-chan string { return h.lines }

// UsageTarget is the container, measured with docker stats.
func (h *dockerHandle) UsageTarget() usage.Target { return usage.Target{Container: h.name} }

func (h *dockerHandle) Wait() int {
	<-h.done
	return h.code
}

func (h *dockerHandle) Stop() {
	h.stopOnce.Do(func() {
		select {
		case <-h.done:
			return
		default:
		}
		timeout := strconv.Itoa(int(h.docker.StopTimeout.Seconds()))
		_ = exec.Command(h.docker.Binary, "stop", "-t", timeout, h.name).Run()
		select {
		case <-h.done:
		case <-time.After(h.docker.StopTimeout + 5*time.Second):
			_ = h.cmd.Process.Kill()
		}
	})
}
