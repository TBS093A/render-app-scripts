// Package relay carries the requests of an inference endpoint into a replica container, and its
// answers back.
//
// The container has no network. While it runs, the agent long-polls the backend for the
// endpoint's requests and writes each one into the requests folder as <id>.json (written to a
// temporary name, then renamed, so the container never reads half a file). The container answers
// with <id>.json in the responses folder ({"output": ...} or {"error": "..."}), which the agent
// sends back and deletes. At most Limit requests wait in the folder at a time, so the other
// replicas of a busy endpoint get the rest.
//
// A streaming request is answered token by token as well: the container appends JSON lines
// ({"tokens": [...], "done": bool, "error": "..."}) to <id>.chunks.jsonl in the responses folder
// and the agent sends each complete line on (stream.go). A request whose client went away gets an
// <id>.cancel marker in the requests folder, which the container checks between tokens.
package relay

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
)

var requestID = regexp.MustCompile(`^[0-9a-f-]{36}$`) // backend ids are UUIDs: safe as file names

const (
	maxAnswers = 64 // per call, as the backend accepts
	maxError   = 10_000
)

// Backend is the part of the protocol client the relay uses.
type Backend interface {
	ClaimRequests(ctx context.Context, attemptID int64, limit int, wait time.Duration) (protocol.ClaimResponse, error)
	SendAnswers(ctx context.Context, attemptID int64, answers []protocol.Answer) error
	SendChunk(ctx context.Context, attemptID int64, chunk protocol.Chunk) (protocol.ChunkResponse, error)
}

type Relay struct {
	Backend      Backend
	AttemptID    int64
	RequestsDir  string
	ResponsesDir string
	Limit        int
	Wait         time.Duration
	Poll         time.Duration
	Retry        time.Duration

	streamMu sync.Mutex
	streams  map[string]streamState // per <id>.chunks.jsonl path
}

func New(backend Backend, attemptID int64, requestsDir, responsesDir string) *Relay {
	return &Relay{
		Backend: backend, AttemptID: attemptID, RequestsDir: requestsDir, ResponsesDir: responsesDir,
		Limit: 4, Wait: 20 * time.Second, Poll: 50 * time.Millisecond, Retry: time.Second,
	}
}

// Prepare creates both folders before the container starts (handed over with the workspace).
func (r *Relay) Prepare() error {
	if err := os.MkdirAll(r.RequestsDir, 0o755); err != nil {
		return err
	}
	return os.MkdirAll(r.ResponsesDir, 0o755)
}

// Run claims and answers until ctx ends (the container ended). A backend saying stop ends the
// claiming only. It returns early only on an auth error.
func (r *Relay) Run(ctx context.Context) error {
	loops := []func(context.Context) error{r.claim, r.answer, r.stream}
	errs := make(chan error, len(loops))
	for _, loop := range loops {
		go func() { errs <- loop(ctx) }()
	}
	for range loops {
		if err := <-errs; err != nil {
			return err
		}
	}
	return nil
}

// --- requests in ---------------------------------------------------------------------------

func (r *Relay) Waiting() int {
	entries, _ := os.ReadDir(r.RequestsDir)
	count := 0
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".json") && !strings.HasPrefix(e.Name(), ".") {
			count++
		}
	}
	return count
}

func (r *Relay) WriteRequest(req protocol.Request) bool {
	if !requestID.MatchString(req.ID) {
		slog.Warn("request id ignored", "attempt", r.AttemptID, "id", req.ID)
		return false
	}
	input := req.Input
	if len(input) == 0 {
		input = json.RawMessage("null")
	}
	partial := filepath.Join(r.RequestsDir, "."+req.ID+".tmp")
	if err := os.WriteFile(partial, input, 0o644); err != nil {
		slog.Warn("request not written", "attempt", r.AttemptID, "error", err)
		return false
	}
	return os.Rename(partial, filepath.Join(r.RequestsDir, req.ID+".json")) == nil
}

func (r *Relay) claim(ctx context.Context) error {
	for ctx.Err() == nil {
		room := r.Limit - r.Waiting()
		if room <= 0 {
			sleep(ctx, r.Poll)
			continue
		}
		resp, err := r.Backend.ClaimRequests(ctx, r.AttemptID, room, r.Wait)
		if protocol.IsAuth(err) {
			return err
		}
		if err != nil {
			if ctx.Err() == nil {
				slog.Warn("claiming requests failed", "attempt", r.AttemptID, "error", err)
				sleep(ctx, r.Retry)
			}
			continue
		}
		for _, req := range resp.Requests {
			r.WriteRequest(req)
		}
		r.Cancel(resp.CancelledRequestIDs)
		if resp.Stop {
			return nil
		}
	}
	return nil
}

// --- answers out ---------------------------------------------------------------------------

type ready struct {
	path   string
	answer protocol.Answer
}

// ReadyAnswers are the complete answer files (the container renames them into place), oldest
// name first.
func (r *Relay) ReadyAnswers() []ready {
	names, _ := filepath.Glob(filepath.Join(r.ResponsesDir, "*.json"))
	sort.Strings(names)
	var found []ready
	for _, path := range names {
		if len(found) == maxAnswers {
			break
		}
		base := filepath.Base(path)
		id := strings.TrimSuffix(base, ".json")
		if strings.HasPrefix(base, ".") || !requestID.MatchString(id) {
			continue
		}
		found = append(found, ready{path, readAnswer(path, id)})
	}
	return found
}

func readAnswer(path, id string) protocol.Answer {
	fail := func(message string) protocol.Answer {
		if len(message) > maxError {
			message = message[:maxError]
		}
		return protocol.Answer{ID: id, Error: &message}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return fail("unreadable answer: " + err.Error())
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal(data, &body); err != nil {
		var any_ any
		if json.Unmarshal(data, &any_) == nil {
			return fail("the answer is not a JSON object")
		}
		return fail("unreadable answer: " + err.Error())
	}
	if raw, ok := body["error"]; ok && string(raw) != "null" {
		var text string
		if json.Unmarshal(raw, &text) != nil {
			text = string(raw)
		}
		return fail(text)
	}
	output := body["output"]
	if len(output) == 0 {
		output = json.RawMessage("null")
	}
	return protocol.Answer{ID: id, Output: output}
}

func (r *Relay) answer(ctx context.Context) error {
	for ctx.Err() == nil {
		found := r.ReadyAnswers()
		if len(found) == 0 {
			sleep(ctx, r.Poll)
			continue
		}
		if _, err := r.FlushStreams(ctx); err != nil { // the tokens before the final answer
			return err
		}
		answers := make([]protocol.Answer, len(found))
		for i, f := range found {
			answers[i] = f.answer
		}
		sent, err := r.send(ctx, answers)
		if err != nil {
			return err
		}
		if !sent {
			sleep(ctx, r.Retry)
			continue
		}
		for _, f := range found {
			_ = os.Remove(f.path)
		}
	}
	return nil
}

// send reports whether the backend took the answers, or refused them for good: they are then
// sent as errors (e.g. an output larger than it takes) rather than sent forever.
func (r *Relay) send(ctx context.Context, answers []protocol.Answer) (bool, error) {
	err := r.Backend.SendAnswers(ctx, r.AttemptID, answers)
	if err == nil {
		return true, nil
	}
	if protocol.IsAuth(err) {
		return false, err
	}
	status := protocol.StatusOf(err)
	if status < 400 || status >= 500 || status == 429 {
		slog.Warn("sending answers failed", "attempt", r.AttemptID, "error", err)
		return false, nil
	}
	slog.Warn("answers rejected", "attempt", r.AttemptID, "error", err)
	allRejected := true
	errors := make([]protocol.Answer, len(answers))
	for i, a := range answers {
		if a.Error == nil || !strings.HasPrefix(*a.Error, "answer rejected") {
			allRejected = false
		}
		message := fmt.Sprintf("answer rejected (%d)", status)
		errors[i] = protocol.Answer{ID: a.ID, Error: &message}
	}
	if allRejected {
		return true, nil // even the errors were refused: give up on these
	}
	return r.send(ctx, errors)
}

func sleep(ctx context.Context, d time.Duration) {
	select {
	case <-ctx.Done():
	case <-time.After(d):
	}
}
