// Package sysinfo reads the hardware inventory (PUT /self) and live metrics (heartbeat) from
// /proc and nvidia-smi: no cgo, so the agent stays a static binary.
package sysinfo

import (
	"bufio"
	"context"
	"fmt"
	"log/slog"
	"math"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/accelerator"
	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
)

// GPU as nvidia-smi reports it. Memory is MiB: the scheduler filters on it; UUID identifies the card.
type GPU struct {
	Index        *int               `json:"index"`
	UUID         string             `json:"uuid,omitempty"`
	Name         string             `json:"name"`
	Vendor       accelerator.Vendor `json:"vendor"`
	Memory       int                `json:"memory"`
	MemoryUsed   *int               `json:"memory_used"`
	Utilization  *int               `json:"utilization"`
	TemperatureC *int               `json:"temperature_c,omitempty"`
	PowerWatts   *float64           `json:"power_watts,omitempty"`
}

// ParseNvidiaSMI parses:
// - 8 columns: index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw
// - 6 columns: index,uuid,name,memory.total,memory.used,utilization.gpu (R02)
// - 5 columns: index,name,memory.total,memory.used,utilization.gpu (legacy)
func ParseNvidiaSMI(output string) []GPU {
	var gpus []GPU
	for _, line := range strings.Split(strings.TrimSpace(output), "\n") {
		parts := strings.Split(line, ",")
		if len(parts) < 3 {
			continue
		}
		for i := range parts {
			parts[i] = strings.TrimSpace(parts[i])
		}
		hasUUID := len(parts) >= 6 || strings.HasPrefix(parts[1], "GPU-") || strings.HasPrefix(parts[1], "MIG-")
		offset := 0
		var uuid string
		if hasUUID {
			uuid = parts[1]
			offset = 1
			if len(parts) < 4 {
				continue
			}
		}
		gpu := GPU{Index: number(parts[0]), UUID: uuid, Name: parts[1+offset], Vendor: accelerator.VendorNVIDIA}
		if memory := number(parts[2+offset]); memory != nil {
			gpu.Memory = *memory
		}
		if len(parts) > 3+offset {
			gpu.MemoryUsed = number(parts[3+offset])
		}
		if len(parts) > 4+offset {
			gpu.Utilization = number(parts[4+offset])
		}
		if len(parts) > 5+offset {
			gpu.TemperatureC = number(parts[5+offset])
		}
		if len(parts) > 6+offset {
			gpu.PowerWatts = floatNumber(parts[6+offset])
		}
		gpus = append(gpus, gpu)
	}
	return gpus
}

func number(value string) *int {
	f, err := strconv.ParseFloat(value, 64) // "[N/A]" -> nil
	if err != nil {
		return nil
	}
	n := int(f)
	return &n
}

func floatNumber(value string) *float64 {
	f, err := strconv.ParseFloat(value, 64) // "[N/A]" -> nil
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return nil
	}
	rounded := math.Round(f*10) / 10
	return &rounded
}

func GPUs() []GPU {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path,
		"--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		slog.Error("nvidia-smi failed", "error", err)
		return nil
	}
	return ParseNvidiaSMI(string(out))
}

// MemInfo returns MemTotal and MemAvailable of /proc/meminfo in KiB.
func MemInfo(text string) (total, available int64) {
	scanner := bufio.NewScanner(strings.NewReader(text))
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) < 2 {
			continue
		}
		value, _ := strconv.ParseInt(fields[1], 10, 64)
		switch fields[0] {
		case "MemTotal:":
			total = value
		case "MemAvailable:":
			available = value
		}
	}
	return total, available
}

// Inventory is the hardware for PUT /self.
func Inventory() (gpus []map[string]any, cpu map[string]any, ram string) {
	gpus = []map[string]any{} // [] rather than null: no GPU
	for _, g := range GPUs() {
		entry := map[string]any{
			"index": g.Index, "name": g.Name, "memory": g.Memory, "memory_used": g.MemoryUsed, "utilization": g.Utilization,
			"vendor": string(g.Vendor), // the scheduler matches accelerator_vendor on it
		}
		if g.UUID != "" {
			entry["uuid"] = g.UUID
		}
		if g.TemperatureC != nil {
			entry["temperature_c"] = *g.TemperatureC
		}
		if g.PowerWatts != nil {
			entry["power_watts"] = *g.PowerWatts
		}
		gpus = append(gpus, entry)
	}
	total, _ := memory()
	cpu = map[string]any{"model": cpuModel(), "logical_cores": runtime.NumCPU()}
	return gpus, cpu, fmt.Sprintf("%.1fGB", float64(total)/(1024*1024))
}

// HostFacts are what the container policy is derived from (slot limits, GPU access, user).
func HostFacts() sandbox.HostFacts {
	total, _ := memory()
	euid, egid := hostIDs()
	return sandbox.HostFacts{
		CPUs:     runtime.NumCPU(), // honours the CPU affinity mask
		MemoryMB: int(total / 1024),
		GPUCount: len(GPUs()),
		EUID:     euid,
		EGID:     egid,
	}
}

// Metrics of the heartbeat. CPU usage is measured between two calls (the heartbeat interval).
type Metrics struct {
	mu   sync.Mutex
	busy uint64
	all  uint64
}

// CPUTimes returns the busy and total jiffies of the "cpu" line of /proc/stat.
func CPUTimes(text string) (busy, total uint64) {
	line, _, _ := strings.Cut(text, "\n")
	fields := strings.Fields(line)
	if len(fields) < 5 || fields[0] != "cpu" {
		return 0, 0
	}
	for i, field := range fields[1:] {
		value, _ := strconv.ParseUint(field, 10, 64)
		total += value
		if i != 3 && i != 4 { // idle, iowait
			busy += value
		}
	}
	return busy, total
}

func (m *Metrics) cpuPercent() float64 {
	busy, all, ok := readCPUTimes()
	if !ok {
		return 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	percent := 0.0
	if all > m.all {
		percent = 100 * float64(busy-m.busy) / float64(all-m.all)
	}
	m.busy, m.all = busy, all
	return math.Round(percent*10) / 10
}

func (m *Metrics) Collect(running int) map[string]any {
	total, available := memory()
	ramPercent := 0.0
	if total > 0 {
		ramPercent = math.Round(1000*float64(total-available)/float64(total)) / 10
	}
	gpus := []map[string]any{}
	for _, g := range GPUs() {
		entry := map[string]any{
			"index":        g.Index,
			"name":         g.Name,
			"memory_total": g.Memory,
			"utilization":  g.Utilization,
			"memory_used":  g.MemoryUsed,
		}
		if g.UUID != "" {
			entry["uuid"] = g.UUID
		}
		if g.TemperatureC != nil {
			entry["temperature_c"] = *g.TemperatureC
		}
		if g.PowerWatts != nil {
			entry["power_watts"] = *g.PowerWatts
		}
		gpus = append(gpus, entry)
	}
	return map[string]any{
		"cpu_percent":      m.cpuPercent(),
		"ram_percent":      ramPercent,
		"running_attempts": running,
		"gpus":             gpus,
	}
}
