// Package attempt is the pure logic of one attempt: its state machine and the mapping of
// container paths to the host. No I/O.
package attempt

import (
	"fmt"
	"path"
	"path/filepath"
	"strings"
	"sync"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

type Phase string

const (
	Queued          Phase = "QUEUED"    // accepted, waiting for a free slot
	Starting        Phase = "STARTING"  // RUNNING reported, downloading inputs
	Running         Phase = "RUNNING"   // the container runs
	Uploading       Phase = "UPLOADING" // the container exited 0, uploading outputs
	Succeeded       Phase = "SUCCEEDED"
	Failed          Phase = "FAILED"
	Stopped         Phase = "STOPPED"          // cancelled by the backend: no final report
	CheckpointSaved Phase = "CHECKPOINT_SAVED" // graceful preemption/drain: checkpoint flushed
)

var transitions = map[Phase][]Phase{
	Queued:    {Starting, Stopped, Failed, CheckpointSaved},
	Starting:  {Running, Stopped, Failed, CheckpointSaved},
	Running:   {Uploading, Stopped, Failed, CheckpointSaved},
	Uploading: {Succeeded, Stopped, Failed, CheckpointSaved},
}

const tailLines = 40

// State of one attempt; safe for concurrent use (the heartbeat stops what the runner runs).
type State struct {
	mu         sync.Mutex
	AttemptID  int64
	phase      Phase
	err        string
	stopReason string
	tail       []string // last log lines, for error reports
}

func NewState(attemptID int64) *State { return &State{AttemptID: attemptID, phase: Queued} }

func (s *State) Phase() Phase {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.phase
}

func terminal(p Phase) bool {
	return p == Succeeded || p == Failed || p == Stopped || p == CheckpointSaved
}

func (s *State) Terminal() bool { return terminal(s.Phase()) }

func (s *State) StopRequested() bool { return s.Phase() == Stopped }

// To moves to the next phase; an illegal move (e.g. after a stop) returns an error.
func (s *State) To(next Phase) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, allowed := range transitions[s.phase] {
		if allowed == next {
			s.phase = next
			return nil
		}
	}
	return fmt.Errorf("attempt %d: %s -> %s", s.AttemptID, s.phase, next)
}

// Stop: the backend says stop. True when something was in flight and must be torn down.
func (s *State) Stop(reason string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if terminal(s.phase) {
		return false
	}
	s.stopReason, s.phase = reason, Stopped
	return true
}

// Checkpoint: graceful preemption/drain requested; true when this call owns flushing the checkpoint.
func (s *State) Checkpoint(reason string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if terminal(s.phase) {
		return false
	}
	s.stopReason, s.phase = reason, CheckpointSaved
	return true
}

// Fail returns false when the attempt already ended (e.g. stopped): then nothing is reported.
func (s *State) Fail(err string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if terminal(s.phase) {
		return false
	}
	s.err, s.phase = err, Failed
	return true
}

func (s *State) Remember(line string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tail = append(s.tail, line)
	if len(s.tail) > tailLines {
		s.tail = s.tail[len(s.tail)-tailLines:]
	}
}

// FinalEvent is the last event to send, or nil when the backend must not hear from us (stopped).
func (s *State) FinalEvent() *protocol.Event {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch s.phase {
	case Succeeded:
		done := 1.0
		return &protocol.Event{Status: protocol.StatusSucceeded, Progress: &done}
	case CheckpointSaved:
		return &protocol.Event{Status: protocol.StatusCheckpointSaved}
	case Failed:
		message := s.err
		if message == "" {
			message = "failed on node"
		}
		if len(s.tail) > 0 {
			message += "\n--- last log lines ---\n" + strings.Join(s.tail, "\n")
		}
		return &protocol.Event{Status: protocol.StatusFailed, Error: &message}
	}
	return nil
}

func ExitError(code int) string {
	if code == 137 {
		return "container killed (exit code 137, out of memory or stopped)"
	}
	return fmt.Sprintf("container exited with code %d", code)
}

// --- paths ---------------------------------------------------------------------------------

type Download struct{ URL, Dest string }

type Paths struct {
	Root      string // <work_dir>/attempt-<id>
	Work      string // host dir mounted at protocol.ContainerWorkRoot
	Inputs    []Download
	OutputDir string // "" when the attempt has no outputs
}

// Log is the full container output; outside Work, so the container cannot replace it.
func (p Paths) Log() string { return filepath.Join(p.Root, "attempt.log") }

// ToHost maps a container path under /work to the host directory and rejects anything outside it.
func ToHost(containerPath, work string) (string, error) {
	if !path.IsAbs(containerPath) {
		return "", fmt.Errorf("path must be absolute: %q", containerPath)
	}
	clean := path.Clean(containerPath)
	if clean == protocol.ContainerWorkRoot {
		return work, nil
	}
	relative, ok := strings.CutPrefix(clean, protocol.ContainerWorkRoot+"/")
	if !ok {
		return "", fmt.Errorf("path %q is outside %s", containerPath, protocol.ContainerWorkRoot)
	}
	return filepath.Join(work, filepath.FromSlash(relative)), nil
}

func PlanPaths(a protocol.Assignment, workDir string) (Paths, error) {
	root := filepath.Join(workDir, fmt.Sprintf("attempt-%d", a.AttemptID))
	p := Paths{Root: root, Work: filepath.Join(root, "work")}
	for _, input := range a.Inputs {
		dest, err := ToHost(input.Path, p.Work)
		if err != nil {
			return Paths{}, err
		}
		p.Inputs = append(p.Inputs, Download{URL: input.URL, Dest: dest})
	}
	if a.Outputs.LocalDir != "" {
		dir, err := ToHost(a.Outputs.LocalDir, p.Work)
		if err != nil {
			return Paths{}, err
		}
		p.OutputDir = dir
	}
	return p, nil
}
