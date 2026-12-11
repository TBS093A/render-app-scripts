package runner

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/pyenv"
	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
)

// pythonManager returns a pyenv.Manager whose uv is a shell script: "venv" creates a python that
// prints its arguments, after sleeping venvDelay seconds.
func pythonManager(t *testing.T, venvDelay string) *pyenv.Manager {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script fake")
	}
	dir := t.TempDir()
	uv := filepath.Join(dir, "uv")
	script := "#!/bin/sh\nsleep " + venvDelay + "\n" +
		"if [ \"$1\" = venv ]; then mkdir -p \"$5/bin\"; printf '#!/bin/sh\\necho MANAGED_PYTHON \"$@\"\\n' > \"$5/bin/python\"; chmod +x \"$5/bin/python\"; fi\n" +
		"echo \"uv $1 ok\"\n"
	if err := os.WriteFile(uv, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return &pyenv.Manager{
		Root:         t.TempDir(),
		TorchBackend: "cpu",
		Environ:      []string{"PATH=" + os.Getenv("PATH")},
		UV:           func(context.Context, io.Writer) (string, error) { return uv, nil },
	}
}

func aiSpec(workDir string) sandbox.Spec {
	return sandbox.Spec{
		Name:    "attempt-ai",
		Command: []string{"python", "-c", "print(1)", "/work/in/model"},
		Mounts:  []sandbox.Mount{{Host: workDir, Container: "/work"}},
		Slots:   1,
		Python:  &pyenv.Runtime{Version: "3.12", Torch: "2.5.1", Packages: []string{"transformers==4.46.3"}},
	}
}

func TestNativeRunnerBuildsTheJobsPythonAndRunsTheScriptWithIt(t *testing.T) {
	nr := NewNative(sandbox.Policy{HostCPUs: 2, HostMemoryMB: 4096}, nil)
	nr.LookPath = func(string) (string, error) { return "", os.ErrNotExist } // no host python at all
	nr.Python = pythonManager(t, "0")
	workDir := t.TempDir()

	h, err := nr.Start(context.Background(), aiSpec(workDir))
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	for line := range h.Lines() {
		lines = append(lines, line)
	}
	log := strings.Join(lines, "\n")
	if code := h.Wait(); code != 0 {
		t.Fatalf("exit %d:\n%s", code, log)
	}
	if !strings.Contains(log, "building python 3.12 environment") || !strings.Contains(log, "uv pip ok") {
		t.Fatalf("the environment build belongs in the attempt log:\n%s", log)
	}
	if !strings.Contains(log, "MANAGED_PYTHON -c print(1) "+filepath.Join(workDir, "in", "model")) {
		t.Fatalf("the script runs with the venv's python and rewritten paths:\n%s", log)
	}

	again, err := nr.Start(context.Background(), aiSpec(workDir))
	if err != nil {
		t.Fatal(err)
	}
	var second []string
	for line := range again.Lines() {
		second = append(second, line)
	}
	if again.Wait() != 0 || strings.Contains(strings.Join(second, "\n"), "building") {
		t.Fatalf("the second attempt reuses the venv:\n%s", strings.Join(second, "\n"))
	}
}

func TestNativeRunnerStopsAnEnvironmentBuild(t *testing.T) {
	nr := NewNative(sandbox.Policy{HostCPUs: 2, HostMemoryMB: 4096}, nil)
	nr.Python = pythonManager(t, "30")
	h, err := nr.Start(context.Background(), aiSpec(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for range h.Lines() {
		}
	}()
	time.Sleep(200 * time.Millisecond)
	stopped := make(chan struct{})
	go func() { h.Stop(); close(stopped) }()
	select {
	case <-stopped:
	case <-time.After(10 * time.Second):
		t.Fatal("Stop must end a running environment build")
	}
	if h.Wait() == 0 {
		t.Fatal("a stopped build is not a success")
	}
}

func TestNativeRunnerOffersAIWorkloadsWhenItBuildsPythonItself(t *testing.T) {
	nr := NewNative(sandbox.Policy{}, nil)
	nr.LookPath = func(string) (string, error) { return "", os.ErrNotExist }
	nr.Python = &pyenv.Manager{}
	kept, missing := nr.SupportedCapabilities([]string{"batch-inference", "inference-server", "video-encode"})
	if strings.Join(kept, ",") != "batch-inference,inference-server" || len(missing) != 1 {
		t.Fatalf("kept %v missing %v", kept, missing)
	}
}
