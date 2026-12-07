// Package progress turns log lines into progress and batches log lines into events. No I/O, no
// clock reads: callers pass the time.
package progress

import (
	"fmt"
	"regexp"
	"strconv"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

// Parser turns log lines into a non-decreasing progress 0..1 following the assignment's spec.
// Kind "frame": (frame - frame_start + 1) / (frame_end - frame_start + 1), e.g. Blender's "Fra:N".
type Parser struct {
	spec  *protocol.ProgressSpec
	re    *regexp.Regexp
	value float64
	seen  bool
}

// NewParser returns a parser; an invalid pattern (Python syntax Go lacks) means no progress.
func NewParser(spec *protocol.ProgressSpec) *Parser {
	p := &Parser{spec: spec}
	if spec != nil {
		p.re, _ = regexp.Compile(spec.Pattern)
	}
	return p
}

// Feed returns the new progress when this line moved it forward.
func (p *Parser) Feed(line string) (float64, bool) {
	if p.re == nil {
		return 0, false
	}
	match := p.re.FindStringSubmatch(line)
	if match == nil {
		return 0, false
	}
	raw := match[0]
	if len(match) > 1 {
		raw = match[1]
	}
	value, ok := p.compute(raw)
	if !ok {
		return 0, false
	}
	value = min(1, max(0, value))
	if p.seen && value <= p.value {
		return 0, false
	}
	p.value, p.seen = value, true
	return value, true
}

func (p *Parser) compute(raw string) (float64, bool) {
	switch p.spec.Kind {
	case "frame":
		if p.spec.FrameStart == nil || p.spec.FrameEnd == nil {
			return 0, false
		}
		start, end := *p.spec.FrameStart, *p.spec.FrameEnd
		total := end - start + 1
		frame, err := strconv.Atoi(raw)
		if total <= 0 || err != nil {
			return 0, false
		}
		return float64(frame-start+1) / float64(total), true
	case "fraction", "percent":
		value, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			return 0, false
		}
		if p.spec.Kind == "percent" {
			value /= 100
		}
		return value, true
	}
	return 0, false
}

// Batcher collects log lines and decides when to flush them (every Interval). The buffer is
// bounded: when the backend is unreachable for long, the oldest lines are dropped and counted.
type Batcher struct {
	Interval  time.Duration
	MaxBuffer int
	lines     []string
	dropped   int
	lastFlush time.Time
	flushed   bool
	progress  *float64 // latest unsent progress
}

func NewBatcher(interval time.Duration) *Batcher {
	return &Batcher{Interval: interval, MaxBuffer: 5 * protocol.MaxLogLinesPerEvent}
}

func (b *Batcher) Add(line string) {
	b.lines = append(b.lines, line)
	b.trim()
}

func (b *Batcher) SetProgress(value float64) { b.progress = &value }

func (b *Batcher) HasData() bool { return len(b.lines) > 0 || b.progress != nil || b.dropped > 0 }

func (b *Batcher) Due(now time.Time) bool {
	if !b.HasData() {
		return false
	}
	if !b.flushed || len(b.lines) >= protocol.MaxLogLinesPerEvent {
		return true
	}
	return now.Sub(b.lastFlush) >= b.Interval
}

// Take returns up to one event's worth of lines plus the pending progress; the rest stays.
func (b *Batcher) Take(now time.Time) ([]string, *float64) {
	n := min(len(b.lines), protocol.MaxLogLinesPerEvent)
	lines := append([]string{}, b.lines[:n]...)
	b.lines = b.lines[n:]
	if b.dropped > 0 {
		note := fmt.Sprintf("[xgpu-agent] %d log lines dropped", b.dropped)
		lines = append([]string{note}, lines[:min(len(lines), protocol.MaxLogLinesPerEvent-1)]...)
		b.dropped = 0
	}
	progress := b.progress
	b.progress = nil
	b.lastFlush, b.flushed = now, true
	return lines, progress
}

// PutBack returns a batch that could not be sent, so it goes out with the next one.
func (b *Batcher) PutBack(lines []string, progress *float64) {
	b.lines = append(append([]string{}, lines...), b.lines...)
	if progress != nil && (b.progress == nil || *progress > *b.progress) {
		b.progress = progress
	}
	b.trim()
}

func (b *Batcher) trim() {
	if overflow := len(b.lines) - b.MaxBuffer; overflow > 0 {
		b.lines = b.lines[overflow:]
		b.dropped += overflow
	}
}
