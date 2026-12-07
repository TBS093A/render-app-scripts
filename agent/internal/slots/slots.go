// Package slots decides which attempts this node holds, which may run now (tasks_limit) and what
// to cancel. Pure logic.
package slots

import (
	"slices"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

type Decision struct {
	Start         []protocol.Assignment // run these now
	StopRunning   []int64               // tear these down (container / downloads)
	DroppedQueued []int64               // cancelled before they started
}

// Slots holds every attempt the backend gave this node until the agent releases it.
//
// Held attempts (queued and running) are all reported in running_attempt_ids, so their leases are
// renewed and the backend does not deliver them again. At most Limit run at the same time; the
// limit is the server's tasks_limit from the backend (1 until it has said otherwise). Lowering it
// never stops running attempts, it only holds back new ones. Not safe for concurrent use.
type Slots struct {
	Limit   int
	running map[int64]protocol.Assignment
	queue   []protocol.Assignment // FIFO
}

func New() *Slots { return &Slots{Limit: 1, running: map[int64]protocol.Assignment{}} }

func (s *Slots) RunningIDs() []int64 {
	ids := make([]int64, 0, len(s.running))
	for id := range s.running {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

func (s *Slots) QueuedIDs() []int64 {
	ids := make([]int64, 0, len(s.queue))
	for _, a := range s.queue {
		ids = append(ids, a.AttemptID)
	}
	return ids
}

func (s *Slots) HeldIDs() []int64 {
	ids := append(s.RunningIDs(), s.QueuedIDs()...)
	slices.Sort(ids)
	return ids
}

func (s *Slots) free() int { return s.Limit - len(s.running) }

// Resize applies the backend's tasks_limit; returns queued attempts that may start now.
func (s *Slots) Resize(limit *int) []protocol.Assignment {
	if limit != nil {
		s.Limit = max(1, *limit)
	}
	return s.fill()
}

func (s *Slots) OnHeartbeat(r protocol.HeartbeatResponse) Decision {
	var d Decision
	if r.TasksLimit != nil {
		s.Limit = max(1, *r.TasksLimit)
	}
	for _, id := range r.Cancel {
		if _, ok := s.running[id]; ok {
			d.StopRunning = append(d.StopRunning, id) // released when its runner finishes
		} else if s.dropQueued(id) {
			d.DroppedQueued = append(d.DroppedQueued, id)
		}
	}
	for _, a := range r.Assignments {
		if slices.Contains(r.Cancel, a.AttemptID) || s.holds(a.AttemptID) {
			continue
		}
		s.queue = append(s.queue, a)
	}
	d.Start = s.fill()
	return d
}

// Release: an attempt finished (any outcome). Returns queued attempts that may start now.
func (s *Slots) Release(attemptID int64) []protocol.Assignment {
	delete(s.running, attemptID)
	s.dropQueued(attemptID)
	return s.fill()
}

func (s *Slots) holds(id int64) bool {
	if _, ok := s.running[id]; ok {
		return true
	}
	return slices.ContainsFunc(s.queue, func(a protocol.Assignment) bool { return a.AttemptID == id })
}

func (s *Slots) dropQueued(id int64) bool {
	i := slices.IndexFunc(s.queue, func(a protocol.Assignment) bool { return a.AttemptID == id })
	if i < 0 {
		return false
	}
	s.queue = slices.Delete(s.queue, i, i+1)
	return true
}

func (s *Slots) fill() []protocol.Assignment {
	var started []protocol.Assignment
	for len(s.queue) > 0 && s.free() > 0 {
		a := s.queue[0]
		s.queue = s.queue[1:]
		s.running[a.AttemptID] = a
		started = append(started, a)
	}
	return started
}
