package agent

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/attempt"
	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
)

func newAgent(h *harness) *Agent {
	inventory := func() ([]map[string]any, map[string]any, string) {
		return []map[string]any{{"name": "RTX", "memory": 24000}}, map[string]any{"logical_cores": 8}, "32.0GB"
	}
	a := New(h.config, h.backend, h.runner, h.transfer, inventory, func(int) map[string]any { return nil })
	a.Version, a.RunnerMode = "0.9.1", "native"
	return a
}

// eventually polls cond for up to 5 s.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timed out waiting for %s", what)
}

func (a *Agent) phaseOf(id int64) attempt.Phase {
	a.mu.Lock()
	defer a.mu.Unlock()
	if e := a.executions[id]; e != nil {
		return e.Phase()
	}
	return ""
}

func (a *Agent) held() []int64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.slots.HeldIDs()
}

func heartbeat(cancel []int64, assignments ...protocol.Assignment) protocol.HeartbeatResponse {
	return protocol.HeartbeatResponse{Assignments: assignments, Cancel: cancel, HeartbeatIntervalSeconds: 0.02}
}

func (b *fakeBackend) respond(r protocol.HeartbeatResponse) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.responses = append(b.responses, r)
}

func TestAgentRegistersRunsAssignmentsWithinTasksLimitAndCancels(t *testing.T) {
	render := blender(50 * time.Millisecond)
	h := newHarness(t, &fakeRunner{script: func(spec sandbox.Spec) script {
		if spec.Name == "xgpu-attempt-3" {
			return script{lines: []string{"Fra:5"}, hang: true}
		}
		return render(spec)
	}})
	h.backend.tasksLimit = 2 // the server's tasks_limit, given at registration
	at := func(id int64) protocol.Assignment {
		return assignmentWith(t, map[string]any{"attempt_id": id})
	}
	h.backend.respond(heartbeat(nil, at(1), at(2), at(3)))
	a := newAgent(h)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- a.Run(ctx) }()

	// attempts 1 and 2 run (limit 2), 3 waits; then 3 starts and hangs until cancelled
	eventually(t, "attempt 3 running", func() bool { return a.phaseOf(3) == attempt.Running })
	h.backend.respond(heartbeat([]int64{3}))
	eventually(t, "nothing held", func() bool { return len(a.held()) == 0 })
	stop()
	if err := <-done; err != nil {
		t.Fatal(err)
	}

	if p := h.backend.selfs[0]; !slices.Equal(p.Capabilities, []string{"blender-render"}) || p.GPU[0]["memory"] != 24000 {
		t.Fatalf("self %+v", p)
	}
	if p := h.backend.selfs[0]; p.AgentVersion != "0.9.1" || p.Runner != "native" {
		t.Fatalf("registration reports the agent's version and runner: %+v", p)
	}
	if !h.runner.cleaned {
		t.Fatal("orphans were not cleaned up")
	}
	for _, id := range []int64{1, 2} {
		if got := h.backend.statuses(id); !slices.Equal(got, []string{"RUNNING", "SUCCEEDED"}) {
			t.Fatalf("attempt %d: %v", id, got)
		}
	}
	if got := h.backend.statuses(3); !slices.Equal(got, []string{"RUNNING"}) {
		t.Fatalf("attempt 3: %v (stopped by the backend: no final status)", got)
	}
	handles := h.runner.started()
	if handles[2].spec.Name != "xgpu-attempt-3" || !handles[2].wasStopped() {
		t.Fatal("attempt 3 must start third (after 1 or 2 ended) and be stopped")
	}
	held := false // every held attempt, also the queued one, was reported in a heartbeat
	for _, ids := range h.backend.heartbeats {
		held = held || slices.Equal(ids, []int64{1, 2, 3})
	}
	if !held {
		t.Fatalf("heartbeats %v", h.backend.heartbeats)
	}
	for _, handle := range handles {
		if handle.spec.Slots != 2 {
			t.Fatal("each container is sized for a host shared by two slots")
		}
	}
}

func TestAgentShutdownFailsRunningAttempts(t *testing.T) {
	h := newHarness(t, runnerOf(script{lines: []string{"Fra:5"}, hang: true}))
	h.backend.respond(heartbeat(nil, assignmentWith(t, map[string]any{"attempt_id": 1})))
	a := newAgent(h)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- a.Run(ctx) }()
	eventually(t, "attempt 1 running", func() bool { return a.phaseOf(1) == attempt.Running })
	stop()
	<-done
	if got := h.backend.statuses(1); !slices.Equal(got, []string{"RUNNING", "FAILED"}) {
		t.Fatalf("statuses %v", got)
	}
	events := h.backend.allEvents()
	if !strings.HasPrefix(*events[len(events)-1].event.Error, "agent shut down") {
		t.Fatal("expected the shutdown as the error")
	}
}

func TestARejectedTokenStopsTheAgent(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	a := New(h.config, rejecting{h.backend}, h.runner, h.transfer, func() ([]map[string]any, map[string]any, string) { return nil, nil, "" }, nil)
	if err := a.Run(context.Background()); !protocol.IsAuth(err) {
		t.Fatalf("got %v", err)
	}
}

type rejecting struct{ *fakeBackend }

func (rejecting) UpdateSelf(context.Context, protocol.SelfPayload) (protocol.SelfResponse, error) {
	return protocol.SelfResponse{}, protocol.ErrAuth
}
