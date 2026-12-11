package sandbox

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/TBS093A/xgpu-agent/agent/internal/config"
)

var (
	cfg     = config.Config{GPUs: "auto", ContainerUser: "auto", ContainerNetwork: "none", PidsLimit: 4096}
	gpuHost = HostFacts{CPUs: 16, MemoryMB: 65536, GPUCount: 2, EUID: 1000, EGID: 1000}
	cpuHost = HostFacts{CPUs: 4, MemoryMB: 8192, GPUCount: 0, EUID: 0, EGID: 0}
)

func TestSlotLimitsSplitTheHostMinusAReserve(t *testing.T) {
	for _, tc := range []struct {
		cpus, memory, slots int
		wantCPUs            float64
		wantMemory          int
	}{
		{16, 65536, 1, 15, 64512},
		{16, 65536, 3, 5, 21504},
		{2, 2048, 1, 2, 2048}, // small hosts keep no reserve
		{4, 4096, 16, 1, 512}, // floors
	} {
		cpus, memory := SlotLimits(tc.cpus, tc.memory, tc.slots)
		if cpus != tc.wantCPUs || memory != tc.wantMemory {
			t.Errorf("SlotLimits(%d, %d, %d) = %v, %d", tc.cpus, tc.memory, tc.slots, cpus, memory)
		}
	}
}

func TestResolveGPUs(t *testing.T) {
	for _, tc := range []struct {
		setting string
		gpus    int
		want    string
	}{{"auto", 2, "all"}, {"auto", 0, ""}, {"none", 2, ""}, {"all", 0, "all"}, {"device=0", 2, "device=0"}} {
		if got := ResolveGPUs(tc.setting, tc.gpus); got != tc.want {
			t.Errorf("ResolveGPUs(%q, %d) = %q", tc.setting, tc.gpus, got)
		}
	}
}

func TestResolveUser(t *testing.T) {
	ok := func(setting string, euid, egid int, want User) {
		if got, err := ResolveUser(setting, euid, egid); err != nil || got != want {
			t.Errorf("ResolveUser(%q, %d) = %v, %v", setting, euid, got, err)
		}
	}
	ok("auto", 1000, 1001, User{1000, 1001}) // a non-root agent: itself
	ok("auto", 0, 0, User{10001, 10001})     // a root agent: the unprivileged image user
	ok("2000:3000", 0, 0, User{2000, 3000})
	ok("1000", 1000, 1000, User{1000, 1000})
	for _, bad := range []struct {
		setting    string
		euid, egid int
	}{{"0:0", 0, 0}, {"2000", 1000, 1000}, {"nobody", 0, 0}} {
		if _, err := ResolveUser(bad.setting, bad.euid, bad.egid); err == nil {
			t.Errorf("ResolveUser(%q) must fail", bad.setting)
		}
	}
}

func TestResourcesFollowTheSlotCountAndTheTaskGPUNeed(t *testing.T) {
	gpuNode, _ := BuildPolicy(cfg, gpuHost)
	if r, _ := gpuNode.Resources(3, true); r != (Resources{5, 21504, "all"}) {
		t.Errorf("gpu task: %+v", r)
	}
	if r, _ := gpuNode.Resources(3, false); r.GPUs != "" { // a CPU task on a GPU node: no GPU access
		t.Errorf("cpu task: %+v", r)
	}
	gpuNode.SlotCPUs, gpuNode.SlotMemoryMB = 2, 4096
	if r, _ := gpuNode.Resources(8, false); r != (Resources{2, 4096, ""}) {
		t.Errorf("fixed: %+v", r)
	}
	cpuNode, _ := BuildPolicy(cfg, cpuHost)
	if _, err := cpuNode.Resources(1, true); !errors.Is(err, ErrNoGPU) {
		t.Errorf("a GPU task on a node without GPU access: %v", err)
	}
}

func TestRunArgsSandboxLimitsAndAttempt(t *testing.T) {
	spec := Spec{
		Name: "xgpu-attempt-1", Image: "xgpu-blender:4.2.23", Command: []string{"blender", "-b"},
		Env:    map[string]string{"B": "2", "A": "1"},
		Mounts: []Mount{{"/var/lib/xgpu-agent/attempt-1/work", "/work"}},
		GPU:    true, Slots: 2,
	}
	user := User{10001, 10001}
	policy := Policy{
		HostCPUs: 6, HostMemoryMB: 9216, User: &user, GPUs: "all", PidsLimit: 4096,
		Network: "none", ReadOnly: true, Tmpfs: []string{"/tmp"}, ExtraArgs: []string{"--shm-size", "1g"},
	}
	got, err := RunArgs(spec, policy)
	want := []string{
		"run", "--rm", "--name", "xgpu-attempt-1", "--label", "xgpu.agent=1",
		"--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
		"--user", "10001:10001", "--read-only", "--tmpfs", "/tmp",
		"--cpus", "2.5", "--memory", "4096m", "--memory-swap", "4096m", "--pids-limit", "4096",
		"--gpus", "all",
		"-v", "/var/lib/xgpu-agent/attempt-1/work:/work:rw", "-e", "A=1", "-e", "B=2",
		"--shm-size", "1g",
		"xgpu-blender:4.2.23", "blender", "-b",
	}
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestSecretValuesNeverGoOnTheCommandLine(t *testing.T) {
	spec := Spec{
		Name: "xgpu-attempt-1", Image: "img", Command: []string{"run"},
		Env:       map[string]string{"A": "1", "HF_TOKEN": "plain"},
		SecretEnv: map[string]string{"HF_TOKEN": "s3cr3t", "B_KEY": "k"},
	}
	got, err := RunArgs(spec, Policy{HostCPUs: 1, HostMemoryMB: 1024})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(got, " ")
	if strings.Contains(joined, "s3cr3t") || strings.Contains(joined, "plain") || strings.Contains(joined, "=k") {
		t.Fatalf("a secret value on the command line: %q", got)
	}
	if !strings.Contains(joined, "-e A=1 -e B_KEY -e HF_TOKEN") {
		t.Fatalf("names expected: %q", got)
	}
	if env := SecretEnviron(spec); !slices.Equal(env, []string{"B_KEY=k", "HF_TOKEN=s3cr3t"}) {
		t.Fatalf("environ %q", env)
	}
	if all := spec.AllEnv(); all["HF_TOKEN"] != "s3cr3t" || all["A"] != "1" {
		t.Fatalf("all env %v", all)
	}
}

func after(args []string, flag string) string {
	if i := slices.Index(args, flag); i >= 0 && i+1 < len(args) {
		return args[i+1]
	}
	return ""
}

func TestASpecCanTakeTheGangNetworkAWritableRootAndItsOwnUser(t *testing.T) {
	policy, _ := BuildPolicy(cfg, cpuHost)
	gang, _ := RunArgs(Spec{Name: "a", Image: "img", Network: "host", ShmSize: "1g"}, policy)
	if after(gang, "--network") != "host" || after(gang, "--shm-size") != "1g" {
		t.Errorf("gang: %q", gang)
	}
	writable, runner := false, User{1001, 1001}
	internet, _ := RunArgs(Spec{Name: "b", Image: "img", Network: "bridge", ReadOnly: &writable, User: &runner}, policy)
	if slices.Contains(internet, "--read-only") || after(internet, "--user") != "1001:1001" || !slices.Contains(internet, "--cap-drop") {
		t.Errorf("internet: %q", internet)
	}
	plain, _ := RunArgs(Spec{Name: "c", Image: "img"}, policy)
	if after(plain, "--network") != "none" || !slices.Contains(plain, "--read-only") || after(plain, "--user") != "10001:10001" || slices.Contains(plain, "--gpus") {
		t.Errorf("plain: %q", plain)
	}
}

func TestRunArgsPassesOnlyAssignedGPUUUIDsAndExplicitResources(t *testing.T) {
	policy, _ := BuildPolicy(cfg, gpuHost)
	args, err := RunArgs(Spec{
		Name:     "xgpu-attempt-42",
		Image:    "xgpu-inference:3",
		Command:  []string{"python", "train.py"},
		GPU:      true,
		GPUUUIDs: []string{"GPU-aaaa-0001", "GPU-aaaa-0003"},
		CPUCores: 8,
		RAMMB:    32768,
		Slots:    2,
	}, policy)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := after(args, "--gpus"); got != "device=GPU-aaaa-0001,GPU-aaaa-0003" {
		t.Fatalf("expected exact GPU device list, got --gpus %q", got)
	}
	if got := after(args, "--cpus"); got != "8" {
		t.Fatalf("expected --cpus 8, got %q", got)
	}
	if got := after(args, "--memory"); got != "32768m" {
		t.Fatalf("expected --memory 32768m, got %q", got)
	}

	// Reject malformed GPU UUID
	if _, err := RunArgs(Spec{Name: "bad", Image: "img", GPU: true, GPUUUIDs: []string{"GPU-1; rm -rf /"}}, policy); err == nil {
		t.Fatal("expected invalid GPU UUID to be rejected")
	}

	// Reject GPU UUIDs on a CPU-only node
	cpuPolicy, _ := BuildPolicy(cfg, cpuHost)
	if _, err := RunArgs(Spec{Name: "nogpu", Image: "img", GPUUUIDs: []string{"GPU-0"}}, cpuPolicy); !errors.Is(err, ErrNoGPU) {
		t.Fatalf("expected ErrNoGPU on CPU host, got %v", err)
	}
}
