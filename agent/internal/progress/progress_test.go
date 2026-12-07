package progress

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

func intp(v int) *int { return &v }

func feed(p *Parser, line string) any {
	if v, ok := p.Feed(line); ok {
		return v
	}
	return nil
}

func TestFrameProgressFollowsTheSpecFormula(t *testing.T) {
	p := NewParser(&protocol.ProgressSpec{Pattern: `Fra:(\d+)`, Kind: "frame", FrameStart: intp(5), FrameEnd: intp(8)})
	for _, step := range []struct {
		line string
		want any
	}{
		{"Fra:5 Mem:1M | Synchronizing", 0.25},
		{"Fra:5 Mem:2M | Rendering", nil}, // same frame
		{"Saved: /work/out/frame_0005.png", nil},
		{"Fra:7 Mem:2M", 0.75},
		{"Fra:6 Mem:2M", nil}, // never goes back
		{"Fra:8", 1.0},
		{"Fra:99", nil}, // clamped to 1.0, no change
	} {
		if got := feed(p, step.line); got != step.want {
			t.Errorf("%q: %v, want %v", step.line, got, step.want)
		}
	}
}

func TestFractionPercentAndMissingSpec(t *testing.T) {
	spec := func(pattern, kind string) *protocol.ProgressSpec {
		return &protocol.ProgressSpec{Pattern: pattern, Kind: kind}
	}
	cases := []struct {
		parser *Parser
		line   string
		want   any
	}{
		{NewParser(spec(`p=([\d.]+)`, "fraction")), "p=0.4", 0.4},
		{NewParser(spec(`(\d+)%`, "percent")), "done 30%", 0.3},
		{NewParser(spec(`x`, "unknown")), "x", nil},
		{NewParser(nil), "Fra:1", nil},
		{NewParser(spec(`Fra:(\d+)`, "frame")), "Fra:1", nil}, // no frame range
	}
	for _, tc := range cases {
		if got := feed(tc.parser, tc.line); got != tc.want {
			t.Errorf("%q: %v, want %v", tc.line, got, tc.want)
		}
	}
}

func at(seconds float64) time.Time {
	return time.Unix(0, 0).Add(time.Duration(seconds * float64(time.Second)))
}

func TestBatcherFlushesEveryIntervalAndCapsEvents(t *testing.T) {
	b := NewBatcher(time.Second)
	if b.Due(at(0)) {
		t.Fatal("nothing to send")
	}
	b.Add("a")
	if !b.Due(at(0)) { // the first batch goes out at once
		t.Fatal("first batch not due")
	}
	if lines, p := b.Take(at(0)); !slices.Equal(lines, []string{"a"}) || p != nil {
		t.Fatalf("%v %v", lines, p)
	}
	b.Add("b")
	b.SetProgress(0.5)
	if b.Due(at(0.5)) || !b.Due(at(1)) {
		t.Fatal("not batched by the interval")
	}
	if lines, p := b.Take(at(1)); !slices.Equal(lines, []string{"b"}) || *p != 0.5 {
		t.Fatalf("%v %v", lines, p)
	}
	for i := range protocol.MaxLogLinesPerEvent + 5 {
		b.Add(fmt.Sprint(i))
	}
	if !b.Due(at(1.1)) { // a full event is due right away
		t.Fatal("full event not due")
	}
	if lines, _ := b.Take(at(1.1)); len(lines) != protocol.MaxLogLinesPerEvent {
		t.Fatalf("%d lines", len(lines))
	}
	if lines, _ := b.Take(at(1.2)); len(lines) != 5 || lines[0] != fmt.Sprint(protocol.MaxLogLinesPerEvent) {
		t.Fatalf("rest %v", lines)
	}
}

func TestBatcherPutBackAndBoundedBuffer(t *testing.T) {
	b := NewBatcher(time.Second)
	b.MaxBuffer = 3
	for _, line := range []string{"a", "b", "c", "d", "e"} {
		b.Add(line)
	}
	if lines, _ := b.Take(at(0)); !slices.Equal(lines, []string{"[xgpu-agent] 2 log lines dropped", "c", "d", "e"}) {
		t.Fatalf("%v", lines)
	}
	b.Add("f")
	b.SetProgress(0.2)
	lines, p := b.Take(at(1))
	b.PutBack(lines, p)
	low, high := 0.1, 0.3
	b.PutBack(nil, &low) // an older, smaller value does not replace a newer one
	if *b.progress != 0.2 {
		t.Fatalf("progress %v", *b.progress)
	}
	b.PutBack(nil, &high)
	if lines, p := b.Take(at(2)); !slices.Equal(lines, []string{"f"}) || *p != 0.3 {
		t.Fatalf("%v %v", lines, *p)
	}
}
