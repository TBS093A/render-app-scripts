package attempt

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

func TestHappyPathAndFinalEvent(t *testing.T) {
	s := NewState(1)
	for _, p := range []Phase{Starting, Running, Uploading, Succeeded} {
		if err := s.To(p); err != nil {
			t.Fatal(err)
		}
	}
	if e := s.FinalEvent(); e.Status != "SUCCEEDED" || *e.Progress != 1 {
		t.Fatalf("%+v", e)
	}
	if s.To(Running) == nil {
		t.Fatal("a finished attempt moved on")
	}
}

func TestFailureCarriesTheLogTail(t *testing.T) {
	s := NewState(1)
	_ = s.To(Starting)
	for i := range 50 {
		s.Remember(fmt.Sprintf("line %d", i))
	}
	if !s.Fail(ExitError(1)) || s.Fail("again") { // the first error wins
		t.Fatal("fail")
	}
	e := s.FinalEvent()
	if e.Status != "FAILED" || !strings.HasPrefix(*e.Error, "container exited with code 1") ||
		!strings.Contains(*e.Error, "line 49") || strings.Contains(*e.Error, "line 9\n") {
		t.Fatalf("%q", *e.Error)
	}
}

func TestAStoppedAttemptReportsNothingAndCannotFailAfterwards(t *testing.T) {
	s := NewState(1)
	_ = s.To(Starting)
	if !s.Stop("cancelled") || s.Stop("twice") || s.Fail("container killed") {
		t.Fatal("stop")
	}
	if s.FinalEvent() != nil || s.To(Running) == nil {
		t.Fatal("a stopped attempt went on")
	}
}

func TestPathsAreMappedUnderTheAttemptDir(t *testing.T) {
	a := protocol.Assignment{
		AttemptID: 7,
		Inputs:    []protocol.InputFile{{URL: "http://s/scene", Path: "/work/in/scene.blend"}},
		Outputs:   protocol.Outputs{LocalDir: "/work/out"},
	}
	p, err := PlanPaths(a, "/data")
	if err != nil {
		t.Fatal(err)
	}
	work := filepath.Join("/data", "attempt-7", "work")
	if p.Work != work || p.Inputs[0].Dest != filepath.Join(work, "in", "scene.blend") || p.OutputDir != filepath.Join(work, "out") {
		t.Fatalf("%+v", p)
	}
	if p.Log() != filepath.Join("/data", "attempt-7", "attempt.log") {
		t.Fatal(p.Log())
	}
}

func TestPathsOutsideWorkAreRejected(t *testing.T) {
	for _, bad := range []string{"/etc/passwd", "/work/../etc/passwd", "relative/file", "/workshop/x"} {
		if _, err := ToHost(bad, "/tmp/w"); err == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
	if got, _ := ToHost("/work", "/tmp/w"); got != "/tmp/w" {
		t.Error(got)
	}
}
