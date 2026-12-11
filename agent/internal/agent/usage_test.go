package agent

import (
	"testing"

	"github.com/TBS093A/xgpu-agent/agent/internal/runner"
	"github.com/TBS093A/xgpu-agent/agent/internal/usage"
)

type measuredHandle struct {
	runner.Handle
	target usage.Target
}

func (h measuredHandle) UsageTarget() usage.Target { return h.target }

type recordingSampler struct{ got map[int64]usage.Target }

func (s *recordingSampler) Sample(targets map[int64]usage.Target) map[int64]usage.Usage {
	s.got = targets
	out := map[int64]usage.Usage{}
	for id := range targets {
		ram := int64(id * 100)
		out[id] = usage.Usage{RAMMB: &ram, Processes: 1}
	}
	return out
}

func TestHeartbeatMetricsCarryEachRunningAttemptsUsage(t *testing.T) {
	sampler := &recordingSampler{}
	a := &Agent{Usage: sampler}
	executions := map[int64]*Execution{
		3: {handle: measuredHandle{target: usage.Target{PID: 4242}}},
		4: {handle: measuredHandle{}}, // its Python environment is still being built
		5: {},                         // not started
	}
	metrics := a.withAttemptUsage(map[string]any{"cpu_percent": 12.0}, executions)

	if len(sampler.got) != 1 || sampler.got[3].PID != 4242 {
		t.Fatalf("sampled %v", sampler.got)
	}
	per, ok := metrics["attempts"].(map[int64]usage.Usage)
	if !ok || *per[3].RAMMB != 300 || metrics["cpu_percent"] != 12.0 {
		t.Fatalf("metrics %v", metrics)
	}
}

func TestHeartbeatMetricsUnchangedWithoutSampler(t *testing.T) {
	metrics := (&Agent{}).withAttemptUsage(map[string]any{"cpu_percent": 1.0}, map[int64]*Execution{1: {}})
	if _, ok := metrics["attempts"]; ok {
		t.Fatal("no sampler, no per-attempt usage")
	}
}
