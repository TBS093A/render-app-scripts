package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
	"github.com/TBS093A/xgpu-agent/agent/internal/runner"
	"github.com/TBS093A/xgpu-agent/agent/internal/sandbox"
)

// script is what a fake container does: print lines (one per delay), write files, exit with code.
type script struct {
	lines      []string
	code       int
	delay      time.Duration
	files      map[string]string // container path -> content
	earlyFiles map[string]string // written before the first line
	hang       bool              // keep running after the lines until stopped
}

type fakeHandle struct {
	spec    sandbox.Spec
	script  script
	lines   chan string
	stop    chan struct{}
	done    chan struct{}
	once    sync.Once
	code    int
	stopped bool
	mu      sync.Mutex
}

func (h *fakeHandle) host(containerPath string) string {
	for _, m := range h.spec.Mounts {
		if rel, ok := strings.CutPrefix(containerPath, m.Container+"/"); ok {
			return filepath.Join(m.Host, rel)
		}
	}
	panic(containerPath + " is not mounted")
}

func (h *fakeHandle) write(files map[string]string) {
	for path, content := range files {
		target := h.host(path)
		_ = os.MkdirAll(filepath.Dir(target), 0o755)
		_ = os.WriteFile(target, []byte(content), 0o644)
	}
}

func (h *fakeHandle) run() {
	defer close(h.done)
	defer close(h.lines)
	h.write(h.script.earlyFiles)
	for _, line := range h.script.lines {
		select {
		case <-h.stop:
			h.code = 137
			return
		case <-time.After(h.script.delay):
		}
		select {
		case h.lines <- line:
		case <-h.stop:
			h.code = 137
			return
		}
	}
	if h.script.hang {
		<-h.stop
		h.code = 137
		return
	}
	h.write(h.script.files)
	h.code = h.script.code
}

func (h *fakeHandle) Lines() <-chan string { return h.lines }
func (h *fakeHandle) Wait() int            { <-h.done; return h.code }
func (h *fakeHandle) Stop() {
	h.once.Do(func() {
		h.mu.Lock()
		h.stopped = true
		h.mu.Unlock()
		close(h.stop)
	})
	<-h.done
}

func (h *fakeHandle) wasStopped() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.stopped
}

type fakeRunner struct {
	mu      sync.Mutex
	script  func(sandbox.Spec) script
	handles []*fakeHandle
	cleaned bool
}

func runnerOf(s script) *fakeRunner {
	return &fakeRunner{script: func(sandbox.Spec) script { return s }}
}

func (r *fakeRunner) ContainerUser() *sandbox.User { return nil } // the attempt dir stays the test's own

func (r *fakeRunner) Start(_ context.Context, spec sandbox.Spec) (runner.Handle, error) {
	h := &fakeHandle{spec: spec, script: r.script(spec), lines: make(chan string), stop: make(chan struct{}), done: make(chan struct{})}
	r.mu.Lock()
	r.handles = append(r.handles, h)
	r.mu.Unlock()
	go h.run()
	return h, nil
}

func (r *fakeRunner) CleanupOrphans(context.Context) { r.cleaned = true }

func (r *fakeRunner) started() []*fakeHandle {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.handles)
}

var hashes = regexp.MustCompile(`#+`)

// blender pretends to be "blender ... -o /work/out/frame_#### -s S -e E -a".
func blender(delay time.Duration) func(sandbox.Spec) script {
	return func(spec sandbox.Spec) script {
		arg := func(flag string) string { return spec.Command[slices.Index(spec.Command, flag)+1] }
		start, _ := strconv.Atoi(arg("-s"))
		end, _ := strconv.Atoi(arg("-e"))
		output := arg("-o")
		s := script{files: map[string]string{}, delay: delay}
		for frame := start; frame <= end; frame++ {
			s.lines = append(s.lines, fmt.Sprintf("Fra:%d Mem:12.00M | Rendering 1 / 64 samples", frame), fmt.Sprintf("Saved: frame %d", frame))
			width := len(hashes.FindString(output))
			name := hashes.ReplaceAllString(output, fmt.Sprintf("%0*d", width, frame)) + ".png"
			s.files[name] = fmt.Sprintf("png %d", frame)
		}
		return s
	}
}

type upload struct{ url, key, content string }

type fakeTransfer struct {
	mu           sync.Mutex
	failDownload bool
	block        bool
	failPut      bool
	downloads    []string
	uploads      []upload
	puts         []upload
	onPut        func()
}

func (t *fakeTransfer) Download(ctx context.Context, url, dest string) error {
	t.mu.Lock()
	t.downloads = append(t.downloads, dest)
	t.mu.Unlock()
	if t.block {
		<-ctx.Done()
		return ctx.Err()
	}
	if t.failDownload {
		return errors.New("download failed: 403")
	}
	_ = os.MkdirAll(filepath.Dir(dest), 0o755)
	return os.WriteFile(dest, []byte("blend"), 0o644)
}

func (t *fakeTransfer) Upload(_ context.Context, target protocol.UploadTarget, key, source string) error {
	data, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.uploads = append(t.uploads, upload{target.URL, key, string(data)})
	return nil
}

func (t *fakeTransfer) Put(_ context.Context, url, source string) error {
	if t.onPut != nil {
		t.onPut()
	}
	if t.failPut {
		return errors.New("upload of attempt.log failed: 403")
	}
	data, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.puts = append(t.puts, upload{url, "", string(data)})
	return nil
}

func (t *fakeTransfer) keys() []string {
	t.mu.Lock()
	defer t.mu.Unlock()
	var keys []string
	for _, u := range t.uploads {
		keys = append(keys, u.key)
	}
	return keys
}

type sentEvent struct {
	attemptID int64
	event     protocol.Event
}

// fakeBackend records events; stopAfter makes the n-th event (1-based) answer stop.
type fakeBackend struct {
	mu         sync.Mutex
	events     []sentEvent
	heartbeats [][]int64
	responses  []protocol.HeartbeatResponse
	selfs      []protocol.SelfPayload
	stopAfter  int
	tasksLimit int
	queued     []protocol.Request // requests of an endpoint replica
	answers    []protocol.Answer
	chunks     []protocol.Chunk
	secrets    map[string]protocol.Secret // what POST /attempts/{id}/secrets resolves
	secretErr  error
}

func newBackend() *fakeBackend { return &fakeBackend{tasksLimit: 1} }

func (b *fakeBackend) UpdateSelf(_ context.Context, p protocol.SelfPayload) (protocol.SelfResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.selfs = append(b.selfs, p)
	limit := b.tasksLimit
	return protocol.SelfResponse{ServerID: 1, Capabilities: p.Capabilities, TasksLimit: &limit}, nil
}

func (b *fakeBackend) Heartbeat(_ context.Context, running []int64, _ map[string]any) (protocol.HeartbeatResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.heartbeats = append(b.heartbeats, slices.Clone(running))
	limit := b.tasksLimit
	resp := protocol.HeartbeatResponse{HeartbeatIntervalSeconds: 0.02}
	if len(b.responses) > 0 {
		resp, b.responses = b.responses[0], b.responses[1:]
	}
	resp.TasksLimit = &limit
	return resp, nil
}

func (b *fakeBackend) SendEvent(_ context.Context, id int64, e protocol.Event) (protocol.EventResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.events = append(b.events, sentEvent{id, e.Normalized()})
	stop := b.stopAfter > 0 && len(b.events) >= b.stopAfter
	return protocol.EventResponse{Accepted: !stop, Stop: stop}, nil
}

func (b *fakeBackend) ClaimRequests(_ context.Context, _ int64, limit int, _ time.Duration) (protocol.ClaimResponse, error) {
	b.mu.Lock()
	n := min(limit, len(b.queued))
	taken := slices.Clone(b.queued[:n])
	b.queued = b.queued[n:]
	b.mu.Unlock()
	if n == 0 {
		time.Sleep(10 * time.Millisecond)
	}
	return protocol.ClaimResponse{Requests: taken}, nil
}

func (b *fakeBackend) SendAnswers(_ context.Context, _ int64, answers []protocol.Answer) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.answers = append(b.answers, answers...)
	return nil
}

func (b *fakeBackend) SendChunk(_ context.Context, _ int64, chunk protocol.Chunk) (protocol.ChunkResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.chunks = append(b.chunks, chunk)
	return protocol.ChunkResponse{Accepted: true}, nil
}

func (b *fakeBackend) ResolveSecrets(_ context.Context, _ int64) (map[string]protocol.Secret, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.secrets, b.secretErr
}

func (b *fakeBackend) RefreshTransfer(_ context.Context, attemptID int64) (protocol.TransferCredentials, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return protocol.TransferCredentials{
		AttemptID:        attemptID,
		ExpiresInSeconds: 3600,
		Outputs: protocol.Outputs{
			Upload: &protocol.UploadTarget{URL: "http://storage.refreshed/bucket", Fields: map[string]string{"policy": "fresh"}},
		},
		LogUpload: "http://storage.refreshed/bucket/log.txt",
	}, nil
}

func (b *fakeBackend) allEvents() []sentEvent {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.events)
}

func (b *fakeBackend) statuses(id int64) []string {
	var out []string
	for _, e := range b.allEvents() {
		if e.attemptID == id && e.event.Status != "" {
			out = append(out, e.event.Status)
		}
	}
	return out
}
