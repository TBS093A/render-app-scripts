package relay

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
)

const (
	idA = "aaaaaaaa-0000-4000-8000-000000000001"
	idB = "bbbbbbbb-0000-4000-8000-000000000002"
)

type backend struct {
	mu      sync.Mutex
	queued  []protocol.Request
	stop    bool
	answers []protocol.Answer
	reject  int // answer calls refused with this status
	limits  []int

	chunks        []protocol.Chunk
	chunkFailures int      // transient failures before chunks are taken
	cancelled     []string // returned by the next chunk call
}

func (b *backend) ClaimRequests(_ context.Context, _ int64, limit int, _ time.Duration) (protocol.ClaimResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.limits = append(b.limits, limit)
	n := min(limit, len(b.queued))
	taken := b.queued[:n]
	b.queued = b.queued[n:]
	return protocol.ClaimResponse{Requests: taken, Stop: b.stop && len(b.queued) == 0}, nil
}

func (b *backend) SendAnswers(_ context.Context, _ int64, answers []protocol.Answer) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.reject != 0 {
		status := b.reject
		if answers[0].Error != nil {
			b.reject = 0 // errors are taken
		}
		return &protocol.Error{Status: status, Message: "rejected"}
	}
	b.answers = append(b.answers, answers...)
	return nil
}

func newRelay(t *testing.T, b *backend) *Relay {
	dir := t.TempDir()
	r := New(b, 7, filepath.Join(dir, "requests"), filepath.Join(dir, "responses"))
	r.Poll, r.Retry = 5*time.Millisecond, 5*time.Millisecond
	if err := r.Prepare(); err != nil {
		t.Fatal(err)
	}
	return r
}

func request(id, input string) protocol.Request {
	return protocol.Request{ID: id, Input: json.RawMessage(input)}
}

func TestRequestsGoInAndAnswersComeBack(t *testing.T) {
	b := &backend{queued: []protocol.Request{request(idA, `{"x":1}`)}}
	r := newRelay(t, b)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { done <- r.Run(ctx) }()
	path := filepath.Join(r.RequestsDir, idA+".json")
	waitFor(t, func() bool { data, _ := os.ReadFile(path); return string(data) == `{"x":1}` })
	_ = os.WriteFile(filepath.Join(r.ResponsesDir, idA+".json"), []byte(`{"output": {"y": 2}}`), 0o644)
	waitFor(t, func() bool { b.mu.Lock(); defer b.mu.Unlock(); return len(b.answers) == 1 })
	cancel()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if string(b.answers[0].Output) != `{"y": 2}` || b.answers[0].Error != nil {
		t.Fatalf("%+v", b.answers[0])
	}
	if _, err := os.Stat(filepath.Join(r.ResponsesDir, idA+".json")); !os.IsNotExist(err) {
		t.Fatal("a sent answer stayed")
	}
}

func TestNoMoreThanLimitRequestsWaitInTheFolder(t *testing.T) {
	b := &backend{}
	for range 6 {
		b.queued = append(b.queued, request(idA, `1`)) // same id: the folder holds one file
	}
	r := newRelay(t, b)
	r.Limit = 2
	for i := range 2 {
		r.WriteRequest(request([]string{idA, idB}[i], `1`))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_ = r.claim(ctx)
	if len(b.limits) != 0 {
		t.Fatalf("claimed with a full folder: %v", b.limits)
	}
}

func TestUnsafeRequestIDsAreNeverFileNames(t *testing.T) {
	r := newRelay(t, &backend{})
	if r.WriteRequest(request("../../etc/passwd", `1`)) || r.Waiting() != 0 {
		t.Fatal("an unsafe id was written")
	}
}

func TestErrorAndBrokenAnswersAreSentAsErrors(t *testing.T) {
	r := newRelay(t, &backend{})
	write := func(id, body string) {
		_ = os.WriteFile(filepath.Join(r.ResponsesDir, id+".json"), []byte(body), 0o644)
	}
	write(idA, `{"error": "CUDA out of memory"}`)
	write(idB, `[1, 2]`)
	write("not-a-request", `{}`)
	found := r.ReadyAnswers()
	if len(found) != 2 || *found[0].answer.Error != "CUDA out of memory" || *found[1].answer.Error != "the answer is not a JSON object" {
		t.Fatalf("%+v", found)
	}
}

func TestAnswersTheBackendRefusesAreSentAsErrorsOnce(t *testing.T) {
	b := &backend{reject: 413}
	r := newRelay(t, b)
	sent, err := r.send(context.Background(), []protocol.Answer{{ID: idA, Output: json.RawMessage(`"huge"`)}})
	if err != nil || !sent || len(b.answers) != 0 {
		t.Fatalf("sent=%v err=%v answers=%+v", sent, err, b.answers)
	}
	b.reject = 413 // even the errors are refused: given up on, not sent forever
	errText := "answer rejected (413)"
	if sent, _ := r.send(context.Background(), []protocol.Answer{{ID: idA, Error: &errText}}); !sent {
		t.Fatal("not given up on")
	}
	b.reject = 503 // a server error is retried later
	if sent, _ := r.send(context.Background(), []protocol.Answer{{ID: idA, Output: json.RawMessage(`1`)}}); sent {
		t.Fatal("a 503 counted as sent")
	}
}

func TestClaimingStopsWhenTheBackendSaysTheAttemptEnded(t *testing.T) {
	b := &backend{queued: []protocol.Request{request(idA, `1`)}, stop: true}
	r := newRelay(t, b)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := r.claim(ctx); err != nil || ctx.Err() != nil || r.Waiting() != 1 {
		t.Fatalf("err=%v ctx=%v waiting=%d", err, ctx.Err(), r.Waiting())
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatal("timed out")
}
