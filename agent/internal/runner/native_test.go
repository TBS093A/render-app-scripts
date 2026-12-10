package runner

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TBS093A/render-app-scripts/agent/internal/sandbox"
)

func TestNativeRunnerRewritesMountPathsAndRunsProcessDirectly(t *testing.T) {
	workDir := t.TempDir()
	outDir := filepath.Join(workDir, "out")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	scriptPath := filepath.Join(workDir, "job.py")
	script := `import os, sys
out_path = sys.argv[1]
with open(out_path, "w") as f:
    f.write("cuda=" + os.environ.get("CUDA_VISIBLE_DEVICES", "") + "|data=" + os.environ.get("DATA_DIR", ""))
print("NATIVE_OK")
`
	if err := os.WriteFile(scriptPath, []byte(script), 0o644); err != nil {
		t.Fatal(err)
	}

	policy := sandbox.Policy{HostCPUs: 2, HostMemoryMB: 4096, GPUs: "all"}
	nr := NewNative(policy, nil)
	if nr.ContainerUser() != nil {
		t.Fatalf("expected nil ContainerUser for native runner")
	}

	h, err := nr.Start(context.Background(), sandbox.Spec{
		Name:     "attempt-native-1",
		Command:  []string{"python3", "/work/job.py", "/work/out/result.txt"},
		Env:      map[string]string{"DATA_DIR": "/work/input"},
		Mounts:   []sandbox.Mount{{Host: workDir, Container: "/work"}, {Host: outDir, Container: "/work/out"}},
		GPU:      true,
		GPUUUIDs: []string{"GPU-abc-123"},
		Slots:    1,
	})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	var lines []string
	for line := range h.Lines() {
		lines = append(lines, line)
	}
	if code := h.Wait(); code != 0 {
		t.Fatalf("expected exit 0, got %d (lines=%v)", code, lines)
	}
	if !strings.Contains(strings.Join(lines, "\n"), "NATIVE_OK") {
		t.Fatalf("expected NATIVE_OK in stdout, got %v", lines)
	}
	raw, err := os.ReadFile(filepath.Join(outDir, "result.txt"))
	if err != nil {
		t.Fatalf("expected output file written via rewritten mount path: %v", err)
	}
	got := string(raw)
	if !strings.Contains(got, "cuda=GPU-abc-123") {
		t.Fatalf("expected leased GPU UUID in CUDA_VISIBLE_DEVICES, got %q", got)
	}
	if !strings.Contains(got, filepath.Join(workDir, "input")) {
		t.Fatalf("expected rewritten DATA_DIR mount path, got %q", got)
	}
}

func TestNativeRunnerResolvesCustomToolOverrideAndRejectsMissingExecutable(t *testing.T) {
	nr := NewNative(sandbox.Policy{HostCPUs: 2, HostMemoryMB: 4096}, map[string]string{
		"blender": "/opt/blender/blender",
	})
	resolved, err := nr.resolveExecutable("blender", nil)
	if err != nil || resolved != "/opt/blender/blender" {
		t.Fatalf("expected custom blender path, got %q err=%v", resolved, err)
	}
	if _, err := nr.resolveExecutable("nonexistent-xgpu-tool-xyz", nil); err == nil {
		t.Fatal("expected error for missing native executable")
	}
}
