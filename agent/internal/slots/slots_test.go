package slots

import (
	"slices"
	"testing"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

func beat(limit *int, cancel []int64, ids ...int64) protocol.HeartbeatResponse {
	r := protocol.HeartbeatResponse{Cancel: cancel, TasksLimit: limit}
	for _, id := range ids {
		r.Assignments = append(r.Assignments, protocol.Assignment{AttemptID: id})
	}
	return r
}

func ids(assignments []protocol.Assignment) []int64 {
	var out []int64
	for _, a := range assignments {
		out = append(out, a.AttemptID)
	}
	return out
}

func limit(n int) *int { return &n }

func TestSlotsFollowTheBackendTasksLimit(t *testing.T) {
	s := New()
	if got := ids(s.OnHeartbeat(beat(limit(2), nil, 1, 2, 3)).Start); !slices.Equal(got, []int64{1, 2}) {
		t.Fatal(got)
	}
	// the owner lowers the limit: running attempts go on, nothing new starts
	if s.OnHeartbeat(beat(limit(1), nil)).Start != nil || s.Release(1) != nil {
		t.Fatal("started over the limit")
	}
	if got := ids(s.Release(2)); !slices.Equal(got, []int64{3}) {
		t.Fatal(got)
	}
	s.OnHeartbeat(beat(nil, nil, 4))
	if got := ids(s.Resize(limit(3))); !slices.Equal(got, []int64{4}) || s.Limit != 3 {
		t.Fatal(got)
	}
}

func TestSlotsQueueTheRestAndNeverDuplicate(t *testing.T) {
	s := New()
	s.Resize(limit(2))
	s.OnHeartbeat(beat(nil, nil, 1, 2, 3))
	if !slices.Equal(s.QueuedIDs(), []int64{3}) || !slices.Equal(s.HeldIDs(), []int64{1, 2, 3}) {
		t.Fatal("queued attempts must be held (their lease is renewed)")
	}
	// the backend delivers ASSIGNED attempts again until they are reported: no duplicates
	if s.OnHeartbeat(beat(nil, nil, 3)).Start != nil {
		t.Fatal("duplicate")
	}
	if got := ids(s.Release(1)); !slices.Equal(got, []int64{3}) || !slices.Equal(s.HeldIDs(), []int64{2, 3}) {
		t.Fatal(got)
	}
}

func TestSlotsCancelRunningAndQueued(t *testing.T) {
	s := New()
	s.OnHeartbeat(beat(nil, nil, 1, 2))
	d := s.OnHeartbeat(beat(nil, []int64{1, 2, 99}))
	if !slices.Equal(d.StopRunning, []int64{1}) || !slices.Equal(d.DroppedQueued, []int64{2}) {
		t.Fatalf("%+v", d)
	}
	if !slices.Equal(s.HeldIDs(), []int64{1}) { // running stays held until its runner finishes
		t.Fatal(s.HeldIDs())
	}
	s.Release(1)
	if len(s.HeldIDs()) != 0 {
		t.Fatal(s.HeldIDs())
	}
	if s.OnHeartbeat(beat(nil, []int64{5}, 5)).Start != nil || len(s.HeldIDs()) != 0 {
		t.Fatal("an attempt cancelled in the same heartbeat started")
	}
}
