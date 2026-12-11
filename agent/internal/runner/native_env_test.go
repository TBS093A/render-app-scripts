package runner

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
)

func envMap(env []string) map[string]string {
	out := map[string]string{}
	for _, entry := range env {
		k, v, _ := strings.Cut(entry, "=")
		out[k] = v
	}
	return out
}

func TestNativeEnvNeverLeaksAgentSecrets(t *testing.T) {
	base := []string{
		"PATH=/usr/bin",
		"HOME=/home/agent",
		"LC_ALL=C.UTF-8",
		"XGPU_SERVER_TOKEN=node-secret",
		"XGPU_BACKEND_URL=https://core",
		"AWS_SECRET_ACCESS_KEY=leak",
		"GITHUB_TOKEN=leak",
	}
	overrides := map[string]string{"JOB_INPUT": "/work/in.json", "XGPU_RANK": "0"}

	env := envMap(buildNativeEnv(base, overrides, nil, []string{"GPU-1"}, ""))

	for _, banned := range []string{"XGPU_SERVER_TOKEN", "XGPU_BACKEND_URL", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"} {
		if _, ok := env[banned]; ok {
			t.Fatalf("%s must not reach a native workload: %v", banned, env)
		}
	}
	for key, want := range map[string]string{
		"PATH": "/usr/bin", "HOME": "/home/agent", "LC_ALL": "C.UTF-8",
		"JOB_INPUT": "/work/in.json", "XGPU_RANK": "0", "CUDA_VISIBLE_DEVICES": "GPU-1", "NVIDIA_VISIBLE_DEVICES": "GPU-1",
	} {
		if env[key] != want {
			t.Fatalf("%s = %q, want %q (env %v)", key, env[key], want, env)
		}
	}
}

func TestNativeEnvAssignmentOverridesReplaceHostValues(t *testing.T) {
	env := buildNativeEnv([]string{"PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=0,1"}, map[string]string{"PATH": "/opt/tool/bin"}, nil, nil, "device=1")
	m := envMap(env)
	if m["PATH"] != "/opt/tool/bin" || m["CUDA_VISIBLE_DEVICES"] != "1" {
		t.Fatalf("overrides not applied: %v", env)
	}
	count := 0
	for _, entry := range env {
		if strings.HasPrefix(entry, "CUDA_VISIBLE_DEVICES=") {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("CUDA_VISIBLE_DEVICES must appear once, got %d: %v", count, env)
	}
}

func TestNativeEnvPointsTheWorkRootAtTheHostFolder(t *testing.T) {
	mounts := []sandbox.Mount{{Host: filepath.Join("srv", "attempt-1", "work"), Container: "/work"}}
	env := envMap(buildNativeEnv(nil, map[string]string{"XGPU_WORK_ROOT": "/work"}, mounts, nil, ""))
	if env["XGPU_WORK_ROOT"] != mounts[0].Host {
		t.Fatalf("XGPU_WORK_ROOT = %q, want the host folder %q", env["XGPU_WORK_ROOT"], mounts[0].Host)
	}
}
