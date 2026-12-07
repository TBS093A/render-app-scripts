package runner

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/sandbox"
)

// Docker and the sandbox against a real docker daemon (no GPU needed); skipped without docker.

const image = "busybox:1.36"

func dockerOrSkip(t *testing.T) *Docker {
	t.Helper()
	if exec.Command("docker", "info").Run() != nil {
		t.Skip("docker is not available")
	}
	_ = exec.Command("docker", "pull", "-q", image).Run()
	user := sandbox.User{UID: os.Geteuid(), GID: os.Getegid()}
	policy := sandbox.Policy{
		HostCPUs: 1, HostMemoryMB: 256, SlotCPUs: 1, SlotMemoryMB: 256, User: &user,
		Network: "none", ReadOnly: true, Tmpfs: []string{"/tmp"}, PidsLimit: 256,
	}
	return NewDocker(policy, "docker")
}

func name() string { return fmt.Sprintf("xgpu-it-%08x", rand.Uint32()) }

func run(t *testing.T, d *Docker, spec sandbox.Spec) ([]string, int) {
	t.Helper()
	handle, err := d.Start(context.Background(), spec)
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	for line := range handle.Lines() {
		lines = append(lines, line)
	}
	return lines, handle.Wait()
}

func TestRunsAContainerWithAMountAndStreamsLines(t *testing.T) {
	d := dockerOrSkip(t)
	work := filepath.Join(t.TempDir(), "work")
	_ = os.MkdirAll(filepath.Join(work, "in"), 0o755)
	_ = os.WriteFile(filepath.Join(work, "in", "scene.blend"), []byte("hello"), 0o644)
	script := "for i in 1 2 3; do echo Fra:$i; done; cat /work/in/scene.blend >&2; echo; mkdir -p /work/out; " +
		"echo png > /work/out/frame_0001.png; exit 3"
	lines, code := run(t, d, sandbox.Spec{Name: name(), Image: image, Command: []string{"sh", "-c", script},
		Mounts: []sandbox.Mount{{Host: work, Container: "/work"}}})
	// stdout keeps its order, but docker interleaves stdout and stderr freely (and may print a
	// swap-limit warning first): the frames in order on stdout, the file's content from stderr.
	var frames []string
	for _, line := range lines {
		if strings.HasPrefix(line, "Fra:") {
			frames = append(frames, line)
		}
	}
	if code != 3 || !slices.Equal(frames, []string{"Fra:1", "Fra:2", "Fra:3"}) || !slices.Contains(lines, "hello") {
		t.Fatalf("%d %q", code, lines)
	}
	if data, _ := os.ReadFile(filepath.Join(work, "out", "frame_0001.png")); string(data) != "png\n" {
		t.Fatalf("%q", data)
	}
}

func TestTheSandboxIsEnforced(t *testing.T) {
	d := dockerOrSkip(t)
	work := filepath.Join(t.TempDir(), "work")
	_ = os.MkdirAll(work, 0o755)
	script := "echo uid=$(id -u); " +
		"touch /etc/x 2>/dev/null && echo rootfs=rw || echo rootfs=ro; " +
		"touch /tmp/x && echo tmp=rw; " +
		"touch /work/x && echo work=rw; " +
		"wget -q -T 2 -O- http://1.1.1.1 >/dev/null 2>&1 && echo net=yes || echo net=no"
	lines, code := run(t, d, sandbox.Spec{Name: name(), Image: image, Command: []string{"sh", "-c", script},
		Mounts: []sandbox.Mount{{Host: work, Container: "/work"}}})
	for _, want := range []string{"uid=" + strconv.Itoa(os.Geteuid()), "rootfs=ro", "tmp=rw", "work=rw", "net=no"} {
		if !slices.Contains(lines, want) {
			t.Errorf("missing %q in %q", want, lines)
		}
	}
	if code != 0 {
		t.Fatal(code)
	}
}

func TestStopEndsARunningContainerAndOrphansAreRemoved(t *testing.T) {
	d := dockerOrSkip(t)
	d.StopTimeout = time.Second
	handle, err := d.Start(context.Background(), sandbox.Spec{Name: name(), Image: image, Command: []string{"sleep", "300"}})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(1500 * time.Millisecond)
	started := time.Now()
	handle.Stop()
	if code := handle.Wait(); code == 0 || time.Since(started) > 15*time.Second {
		t.Fatalf("exit %d after %s", code, time.Since(started))
	}
	d.CleanupOrphans(context.Background()) // nothing left: must not fail
}
