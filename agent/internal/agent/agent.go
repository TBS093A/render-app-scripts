// Package agent orchestrates the node: registration, the heartbeat loop and the execution of
// attempts. It talks to the world only through its ports (Backend, runner.Runner,
// transfer.Transfer), so tests swap them for fakes.
package agent

import (
	"context"
	"log/slog"
	"sync"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/config"
	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
	"github.com/TBS093A/xgpu-agent/agent/internal/runner"
	"github.com/TBS093A/xgpu-agent/agent/internal/slots"
	"github.com/TBS093A/xgpu-agent/agent/internal/transfer"
	"github.com/TBS093A/xgpu-agent/agent/internal/usage"
)

// UsageSampler measures what each running attempt uses (see usage.Sampler).
type UsageSampler interface {
	Sample(targets map[int64]usage.Target) map[int64]usage.Usage
}

// Inventory is the hardware for PUT /self.
type Inventory func() (gpus []map[string]any, cpu map[string]any, ram string)

// deps are what every execution shares with the agent.
type deps struct {
	config   config.Config
	backend  Backend
	runner   runner.Runner
	transfer transfer.Transfer
	now      func() time.Time
}

type Agent struct {
	deps
	inventory Inventory
	metrics   func(running int) map[string]any
	// Usage adds each running attempt's CPU, RAM and GPU memory to the heartbeat metrics
	// ("attempts", keyed by attempt id). Nil reports none.
	Usage UsageSampler

	mu         sync.Mutex
	slots      *slots.Slots // sized by the backend (tasks_limit) on registration and every heartbeat
	executions map[int64]*Execution
	running    sync.WaitGroup
	fatal      error
	wake       chan struct{}
	interval   time.Duration

	// Version and RunnerMode are reported on registration (PUT /self).
	Version    string
	RunnerMode string
}

func New(c config.Config, backend Backend, r runner.Runner, t transfer.Transfer, inventory Inventory, metrics func(int) map[string]any) *Agent {
	return &Agent{
		deps:       deps{config: c, backend: backend, runner: r, transfer: t, now: time.Now},
		inventory:  inventory,
		metrics:    metrics,
		slots:      slots.New(),
		executions: map[int64]*Execution{},
		wake:       make(chan struct{}, 1),
		interval:   5 * time.Second,
	}
}

func optional(value string) *string {
	if value == "" {
		return nil
	}
	return &value
}

func (a *Agent) Register(ctx context.Context) (protocol.SelfResponse, error) {
	gpus, cpu, ram := a.inventory()
	labels := a.config.Labels
	if len(labels) == 0 {
		labels = nil
	}
	result, err := a.backend.UpdateSelf(ctx, protocol.SelfPayload{
		GPU: gpus, CPU: cpu, RAM: ram,
		Capabilities: a.config.Capabilities,
		Site:         optional(a.config.Site),
		Labels:       labels,
		Address:      optional(a.config.Address),
		AgentVersion: a.Version,
		Runner:       a.RunnerMode,
	})
	if err != nil {
		return result, err
	}
	a.mu.Lock()
	for _, assignment := range a.slots.Resize(result.TasksLimit) {
		a.launch(assignment)
	}
	limit := a.slots.Limit
	a.mu.Unlock()
	slog.Info("registered", "server", result.ServerID, "capabilities", result.Capabilities, "gpus", len(gpus), "tasks_limit", limit)
	return result, nil
}

// Run registers (retrying while the backend is not up) and heartbeats until ctx ends, then
// shuts down. It returns an error only for a rejected server token.
func (a *Agent) Run(ctx context.Context) error {
	for delay := time.Second; ; delay = min(time.Minute, delay*2) {
		_, err := a.Register(ctx)
		if err == nil {
			break
		}
		if protocol.IsAuth(err) {
			return err
		}
		slog.Warn("registration failed, retrying", "error", err, "in", delay)
		if !wait(ctx, nil, delay) {
			return nil
		}
	}
	a.runner.CleanupOrphans(ctx)
	defer a.Shutdown()

	interval, failures := 5*time.Second, 0
	for ctx.Err() == nil {
		if err := a.fatalError(); err != nil {
			return err
		}
		err := a.HeartbeatOnce(ctx)
		switch {
		case err == nil:
			interval, failures = a.interval, 0
		case protocol.IsAuth(err):
			return err
		case ctx.Err() != nil:
			return nil
		default:
			failures++
			interval = min(30*time.Second, time.Duration(1<<min(failures, 5))*time.Second)
			slog.Warn("heartbeat failed, retrying", "error", err, "in", interval)
		}
		wait(ctx, a.wake, interval)
	}
	return a.fatalError()
}

// withAttemptUsage adds metrics["attempts"]: each running attempt's usage, keyed by its id.
func (a *Agent) withAttemptUsage(metrics map[string]any, executions map[int64]*Execution) map[string]any {
	if a.Usage == nil {
		return metrics
	}
	targets := map[int64]usage.Target{}
	for id, e := range executions {
		if t := e.usageTarget(); t != (usage.Target{}) {
			targets[id] = t
		}
	}
	per := a.Usage.Sample(targets)
	if len(per) == 0 {
		return metrics
	}
	if metrics == nil {
		metrics = map[string]any{}
	}
	metrics["attempts"] = per
	return metrics
}

func (a *Agent) HeartbeatOnce(ctx context.Context) error {
	a.mu.Lock()
	held, running := a.slots.HeldIDs(), len(a.slots.RunningIDs())
	executions := make(map[int64]*Execution, len(a.executions))
	for id, e := range a.executions {
		executions[id] = e
	}
	a.mu.Unlock()
	resp, err := a.backend.Heartbeat(ctx, held, a.withAttemptUsage(a.metrics(running), executions))
	if err != nil {
		return err
	}
	a.mu.Lock()
	a.interval = max(10*time.Millisecond, time.Duration(resp.HeartbeatIntervalSeconds*float64(time.Second)))
	decision := a.slots.OnHeartbeat(resp)
	var stop []*Execution
	for _, id := range decision.StopRunning {
		if e := a.executions[id]; e != nil {
			stop = append(stop, e)
		}
	}
	type checkpointReq struct {
		exec   *Execution
		grace  time.Duration
		reason string
	}
	var checkpoints []checkpointReq
	for _, dir := range resp.Checkpoint {
		if e := a.executions[dir.AttemptID]; e != nil {
			grace := time.Duration(dir.GraceSeconds) * time.Second
			if grace <= 0 {
				grace = 30 * time.Second
			}
			checkpoints = append(checkpoints, checkpointReq{exec: e, grace: grace, reason: dir.Reason})
		}
	}
	for _, assignment := range decision.Start {
		a.launch(assignment)
	}
	a.mu.Unlock()
	for _, id := range decision.DroppedQueued {
		slog.Info("attempt cancelled before it started", "attempt", id)
	}
	for _, cp := range checkpoints {
		go cp.exec.CheckpointAndStop(cp.grace, cp.reason)
	}
	for _, e := range stop {
		go e.Stop("cancelled by backend") // the container takes a while to stop
	}
	return nil
}

// launch starts an execution; a.mu is held.
func (a *Agent) launch(assignment protocol.Assignment) {
	slog.Info("attempt", "attempt", assignment.AttemptID, "job", assignment.JobID, "task", assignment.TaskID, "workload", assignment.WorkloadType)
	e := newExecution(assignment, a.deps, a.slots.Limit)
	a.executions[assignment.AttemptID] = e
	a.running.Add(1)
	go func() {
		defer a.running.Done()
		_, err := e.Run()
		a.mu.Lock()
		if protocol.IsAuth(err) && a.fatal == nil {
			a.fatal = err
		}
		delete(a.executions, e.ID())
		for _, next := range a.slots.Release(e.ID()) {
			a.launch(next)
		}
		a.mu.Unlock()
		a.wakeUp() // heartbeat soon: a free slot may take new work
	}()
}

func (a *Agent) wakeUp() {
	select {
	case a.wake <- struct{}{}:
	default:
	}
}

func (a *Agent) fatalError() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.fatal
}

// ShutdownNotifier is an optional Backend capability for controlled agent shutdown (S05).
type ShutdownNotifier interface {
	RequestShutdown(ctx context.Context, graceSeconds int, reason string) (protocol.ShutdownResponse, error)
}

// Shutdown stops every active attempt cleanly and waits for them to finish.
// Checkpointing workloads (Outputs.SyncDirs non-empty) flush their checkpoints and report
// CHECKPOINT_SAVED instead of failing, preventing an uncontrolled mass-restart (S05 + T04).
func (a *Agent) Shutdown() {
	a.mu.Lock()
	executions := make([]*Execution, 0, len(a.executions))
	hasCheckpointing := false
	for _, e := range a.executions {
		executions = append(executions, e)
		if len(e.assignment.Outputs.SyncDirs) > 0 {
			hasCheckpointing = true
		}
	}
	a.mu.Unlock()

	if hasCheckpointing {
		if notifier, ok := a.backend.(ShutdownNotifier); ok {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_, _ = notifier.RequestShutdown(ctx, 60, "controlled agent shutdown")
			cancel()
		}
	}
	for _, e := range executions {
		if len(e.assignment.Outputs.SyncDirs) > 0 {
			go e.CheckpointAndStop(60*time.Second, "controlled agent shutdown")
		} else {
			go e.FailAndStop("agent shut down")
		}
	}
	a.running.Wait()
}

// wait sleeps for d; it returns false when ctx ended and early when wake fires.
func wait(ctx context.Context, wake <-chan struct{}, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-wake:
	case <-timer.C:
	}
	return true
}
