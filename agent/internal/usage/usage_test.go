package usage

import (
	"testing"
	"time"
)

func TestParseComputeApps(t *testing.T) {
	got, ok := ParseComputeApps("1234, 812\n1234, 100\n77, 40\n")
	if !ok || got[1234] != 912 || got[77] != 40 {
		t.Fatalf("got %v ok=%v", got, ok)
	}
	if _, ok := ParseComputeApps("1234, [N/A]\n"); ok {
		t.Fatal("WDDM [N/A] must mean per-process GPU memory is unknown")
	}
	if got, ok := ParseComputeApps(""); !ok || len(got) != 0 {
		t.Fatal("no GPU process is a known zero")
	}
}

func TestParseDockerStats(t *testing.T) {
	got, ok := ParseDockerStats("153.20%;1.5GiB / 31.2GiB\n")
	if !ok || got.cpuPercent != 153.2 || got.ramMB != 1536 {
		t.Fatalf("got %+v ok=%v", got, ok)
	}
	if got, ok := ParseDockerStats("0.00%;512KiB / 1GiB"); !ok || got.ramMB != 0 {
		t.Fatalf("got %+v ok=%v", got, ok)
	}
	if _, ok := ParseDockerStats("--;--"); ok {
		t.Fatal("a stopped container has no stats")
	}
	if pids := ParseDockerTop("PID\n4321\n4400\n"); len(pids) != 2 || pids[1] != 4400 {
		t.Fatalf("pids %v", pids)
	}
}

func TestDescendants(t *testing.T) {
	parents := map[int]int{1: 0, 10: 1, 11: 10, 12: 10, 20: 1}
	tree := descendants(10, parents)
	if len(tree) != 3 || !tree[10] || !tree[11] || !tree[12] || tree[20] {
		t.Fatalf("tree %v", tree)
	}
	if len(descendants(99, parents)) != 0 {
		t.Fatal("an ended root has no tree")
	}
}

func TestSamplerNativeCPURateRAMAndGPU(t *testing.T) {
	now := time.Unix(1000, 0)
	cpuSeconds := 10.0
	s := NewSampler()
	s.now = func() time.Time { return now }
	s.cpus = 4
	s.tree = func(root int) []process {
		return []process{{PID: root, CPUSeconds: cpuSeconds, RSSBytes: 300 << 20}, {PID: root + 1, RSSBytes: 212 << 20}}
	}
	s.gpuMemory = func() (map[int]int64, bool) { return map[int]int64{501: 900, 999: 50}, true }
	targets := map[int64]Target{7: {PID: 500}}

	first := s.Sample(targets)[7]
	if first.CPUPercent != nil {
		t.Fatal("the first reading has no rate yet")
	}
	if *first.RAMMB != 512 || *first.GPUMemoryMB != 900 || first.Processes != 2 {
		t.Fatalf("first %+v", first)
	}

	now = now.Add(10 * time.Second)
	cpuSeconds += 20 // 2 of 4 cores busy for 10 s
	second := s.Sample(targets)[7]
	if second.CPUPercent == nil || *second.CPUPercent != 50 {
		t.Fatalf("cpu %v", second.CPUPercent)
	}

	s.Sample(map[int64]Target{})
	if len(s.prev) != 0 {
		t.Fatal("finished attempts are forgotten")
	}
}

func TestSamplerContainerAndUnknownGPU(t *testing.T) {
	s := NewSampler()
	s.cpus = 8
	s.container = func(name string) (containerStats, bool) {
		return containerStats{cpuPercent: 200, ramMB: 2048, pids: []int{1, 2}}, name == "xgpu-attempt-9"
	}
	s.gpuMemory = func() (map[int]int64, bool) { return nil, false }
	got := s.Sample(map[int64]Target{9: {Container: "xgpu-attempt-9"}, 10: {Container: "gone"}})
	u, ok := got[9]
	if !ok || *u.CPUPercent != 25 || *u.RAMMB != 2048 || u.GPUMemoryMB != nil || u.Processes != 2 {
		t.Fatalf("got %+v", got)
	}
	if _, ok := got[10]; ok {
		t.Fatal("a container that is gone reports nothing")
	}
}
