// Package usage measures what each running attempt uses: CPU, memory and GPU memory of its
// process tree (native runner) or its container (docker runner). No cgo: /proc on Linux, the
// Win32 API on Windows, the docker CLI for containers and nvidia-smi for GPU memory.
package usage

import (
	"bufio"
	"context"
	"math"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Target is how an attempt's processes are found: the root process of a native attempt, or
// the name of its container.
type Target struct {
	PID       int
	Container string
}

// Usage of one attempt. A nil field could not be measured on this host (e.g. per-process GPU
// memory under the Windows WDDM driver model).
type Usage struct {
	CPUPercent  *float64 `json:"cpu_percent"` // share of the whole host, 0-100
	RAMMB       *int64   `json:"ram_mb"`
	GPUMemoryMB *int64   `json:"gpu_memory_mb"`
	Processes   int      `json:"processes"`
}

// Sampler keeps the previous CPU reading of every attempt, so the next one yields a rate.
type Sampler struct {
	mu   sync.Mutex
	prev map[int64]cpuReading
	// overridable in tests
	now       func() time.Time
	cpus      int
	tree      func(root int) []process
	container func(name string) (containerStats, bool)
	gpuMemory func() (map[int]int64, bool)
}

type cpuReading struct {
	at      time.Time
	seconds float64 // CPU time the attempt's processes used so far
}

// process is one live process of an attempt's tree.
type process struct {
	PID        int
	CPUSeconds float64
	RSSBytes   int64
}

type containerStats struct {
	cpuPercent float64 // docker's: 100 = one core
	ramMB      int64
	pids       []int
}

func NewSampler() *Sampler {
	return &Sampler{
		prev:      map[int64]cpuReading{},
		now:       time.Now,
		cpus:      runtime.NumCPU(),
		tree:      processTree,
		container: dockerStats,
		gpuMemory: nvidiaProcessMemory,
	}
}

// Sample measures every target; attempts no longer given are forgotten.
func (s *Sampler) Sample(targets map[int64]Target) map[int64]Usage {
	out := make(map[int64]Usage, len(targets))
	if len(targets) == 0 {
		s.mu.Lock()
		clear(s.prev)
		s.mu.Unlock()
		return out
	}
	gpu, gpuKnown := s.gpuMemory()
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for id, target := range targets {
		var u Usage
		var pids []int
		switch {
		case target.Container != "":
			stats, ok := s.container(target.Container)
			if !ok {
				continue
			}
			cpu := round1(stats.cpuPercent / float64(max(1, s.cpus)))
			ram := stats.ramMB
			u.CPUPercent, u.RAMMB, u.Processes, pids = &cpu, &ram, len(stats.pids), stats.pids
		case target.PID > 0:
			procs := s.tree(target.PID)
			if len(procs) == 0 {
				continue
			}
			var seconds float64
			var rss int64
			for _, p := range procs {
				seconds += p.CPUSeconds
				rss += p.RSSBytes
				pids = append(pids, p.PID)
			}
			ram := rss / (1 << 20)
			u.RAMMB, u.Processes = &ram, len(procs)
			if before, ok := s.prev[id]; ok && now.After(before.at) && seconds >= before.seconds {
				wall := now.Sub(before.at).Seconds() * float64(max(1, s.cpus))
				cpu := round1(math.Min(100, 100*(seconds-before.seconds)/wall))
				u.CPUPercent = &cpu
			}
			s.prev[id] = cpuReading{at: now, seconds: seconds}
		default:
			continue // the environment is still being built: no process yet
		}
		if gpuKnown {
			var mb int64
			for _, pid := range pids {
				mb += gpu[pid]
			}
			u.GPUMemoryMB = &mb
		}
		out[id] = u
	}
	for id := range s.prev {
		if _, ok := targets[id]; !ok {
			delete(s.prev, id)
		}
	}
	return out
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }

// nvidiaProcessMemory maps the pid of every GPU process to its GPU memory (MiB). ok is false
// when nvidia-smi is missing or cannot tell per process (WDDM reports "[N/A]").
func nvidiaProcessMemory() (map[int]int64, bool) {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return nil, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil, false
	}
	return ParseComputeApps(string(out))
}

// ParseComputeApps parses `nvidia-smi --query-compute-apps=pid,used_memory` CSV.
func ParseComputeApps(text string) (map[int]int64, bool) {
	found := map[int]int64{}
	scanner := bufio.NewScanner(strings.NewReader(text))
	for scanner.Scan() {
		pidText, memText, ok := strings.Cut(scanner.Text(), ",")
		if !ok {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(pidText))
		if err != nil {
			continue
		}
		mem, err := strconv.ParseInt(strings.TrimSpace(memText), 10, 64)
		if err != nil {
			return nil, false // "[N/A]": this driver does not report per-process memory
		}
		found[pid] += mem
	}
	return found, true
}

// dockerStats reads one container's CPU, memory and host pids with the docker CLI.
func dockerStats(name string) (containerStats, bool) {
	path, err := exec.LookPath("docker")
	if err != nil {
		return containerStats{}, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, "stats", "--no-stream", "--format", "{{.CPUPerc}};{{.MemUsage}}", name).Output()
	if err != nil {
		return containerStats{}, false
	}
	stats, ok := ParseDockerStats(string(out))
	if !ok {
		return containerStats{}, false
	}
	if top, err := exec.CommandContext(ctx, path, "top", name, "-eo", "pid").Output(); err == nil {
		stats.pids = ParseDockerTop(string(top))
	}
	return stats, true
}

// ParseDockerStats parses one `docker stats --format "{{.CPUPerc}};{{.MemUsage}}"` line,
// e.g. "153.20%;1.5GiB / 31.2GiB".
func ParseDockerStats(line string) (containerStats, bool) {
	cpuText, memText, ok := strings.Cut(strings.TrimSpace(line), ";")
	if !ok {
		return containerStats{}, false
	}
	cpu, err := strconv.ParseFloat(strings.TrimSuffix(strings.TrimSpace(cpuText), "%"), 64)
	if err != nil {
		return containerStats{}, false
	}
	used, _, _ := strings.Cut(memText, "/")
	mb, ok := parseSize(strings.TrimSpace(used))
	if !ok {
		return containerStats{}, false
	}
	return containerStats{cpuPercent: cpu, ramMB: mb}, true
}

// ParseDockerTop reads the pid column of `docker top NAME -eo pid`.
func ParseDockerTop(text string) []int {
	var pids []int
	for _, line := range strings.Split(text, "\n") {
		if pid, err := strconv.Atoi(strings.TrimSpace(line)); err == nil {
			pids = append(pids, pid)
		}
	}
	return pids
}

// parseSize turns docker's sizes (B, KiB, MiB, GiB, kB, MB, GB) into MiB.
func parseSize(text string) (int64, bool) {
	units := []struct {
		suffix string
		bytes  float64
	}{
		{"GiB", 1 << 30}, {"MiB", 1 << 20}, {"KiB", 1 << 10},
		{"GB", 1e9}, {"MB", 1e6}, {"kB", 1e3}, {"B", 1},
	}
	for _, unit := range units {
		if number, ok := strings.CutSuffix(text, unit.suffix); ok {
			value, err := strconv.ParseFloat(strings.TrimSpace(number), 64)
			if err != nil {
				return 0, false
			}
			return int64(value * unit.bytes / (1 << 20)), true
		}
	}
	return 0, false
}

// descendants returns root and every process below it, given each process's parent.
func descendants(root int, parents map[int]int) map[int]bool {
	children := map[int][]int{}
	for pid, parent := range parents {
		children[parent] = append(children[parent], pid)
	}
	tree := map[int]bool{}
	if _, alive := parents[root]; !alive {
		return tree
	}
	queue := []int{root}
	for len(queue) > 0 {
		pid := queue[0]
		queue = queue[1:]
		if tree[pid] {
			continue
		}
		tree[pid] = true
		queue = append(queue, children[pid]...)
	}
	return tree
}
