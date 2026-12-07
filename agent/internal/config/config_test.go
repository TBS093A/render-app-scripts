package config

import (
	"maps"
	"slices"
	"testing"
	"time"
)

func env(values map[string]string) func(string) string {
	return func(name string) string { return values[name] }
}

var base = map[string]string{"XGPU_BACKEND_URL": "http://b", "XGPU_SERVER_TOKEN": "t"}

func with(changes map[string]string) map[string]string {
	out := maps.Clone(base)
	maps.Copy(out, changes)
	return out
}

func TestFromEnv(t *testing.T) {
	c, err := FromEnv(env(with(map[string]string{
		"XGPU_CAPABILITIES":      "blender-render, test-gang",
		"XGPU_SITE":              "lab",
		"XGPU_LABELS":            "rack=a,zone = 1",
		"XGPU_WORK_DIR":          "/data/x",
		"XGPU_GPUS":              "device=0",
		"XGPU_SLOT_CPUS":         "2.5",
		"XGPU_SLOT_MEMORY_MB":    "8192",
		"XGPU_DOCKER_EXTRA_ARGS": `--shm-size 8g --label "a b"`,
		"XGPU_ADDRESS":           "10.8.0.3",
		"XGPU_SYNC_SECONDS":      "30",
	})))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.Capabilities, []string{"blender-render", "test-gang"}) || !maps.Equal(c.Labels, map[string]string{"rack": "a", "zone": "1"}) {
		t.Fatalf("%+v", c)
	}
	if c.WorkDir != "/data/x" || c.GPUs != "device=0" || c.SlotCPUs != 2.5 || c.SlotMemoryMB != 8192 || c.Address != "10.8.0.3" || c.Sync != 30*time.Second {
		t.Fatalf("%+v", c)
	}
	if !slices.Equal(c.DockerExtraArgs, []string{"--shm-size", "8g", "--label", "a b"}) {
		t.Fatalf("%q", c.DockerExtraArgs)
	}
}

func TestDefaults(t *testing.T) {
	c, err := FromEnv(env(base))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.Capabilities, []string{"blender-render"}) || c.Site != "" || c.GPUs != "auto" || c.ContainerUser != "auto" ||
		c.ContainerNetwork != "none" || c.SlotCPUs != 0 || c.GangNetwork != "host" || c.GangShmSize != "1g" ||
		c.LogFlush != time.Second || c.PidsLimit != 4096 || c.AllowInternet || c.InternetUser != "1001:1001" {
		t.Fatalf("%+v", c)
	}
}

func TestBadSettingsAreRefused(t *testing.T) {
	for _, bad := range []map[string]string{
		{"XGPU_SERVER_TOKEN": ""},
		{"XGPU_LABELS": "nokey"},
		{"XGPU_SLOT_MEMORY_MB": "64"},
		{"XGPU_SLOT_CPUS": "x"},
		{"XGPU_ADDRESS": "10.0.0.1; rm -rf /"},
		{"XGPU_DOCKER_EXTRA_ARGS": `--label "open`},
	} {
		if _, err := FromEnv(env(with(bad))); !IsError(err) {
			t.Errorf("%v accepted (%v)", bad, err)
		}
	}
}
