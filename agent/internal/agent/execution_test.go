package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/attempt"
	"github.com/TBS093A/xgpu-agent/agent/internal/config"
	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
)

const blenderAssignment = `{
	"attempt_id": 7, "job_id": "job-1", "task_id": 3, "workload_type": "blender-render",
	"rank": 0, "group_size": 1, "lease_seconds": 60, "image": "linuxserver/blender:4.2.3",
	"command": ["blender", "-b", "/work/in/scene.blend", "-o", "/work/out/frame_####", "-s", "5", "-e", "8", "-a"],
	"env": {},
	"inputs": [{"url": "http://s/xgpu/1/scene.blend?signature=fake", "path": "/work/in/scene.blend"}],
	"outputs": {"local_dir": "/work/out", "prefix": "1/renders/job-1/",
		"upload": {"url": "http://s/xgpu", "fields": {"key": "1/renders/job-1/${filename}", "policy": "p"}}},
	"progress": {"pattern": "Fra:(\\d+)", "kind": "frame", "frame_start": 5, "frame_end": 8}
}`

// assignmentWith is the blender assignment with top-level fields replaced.
func assignmentWith(t *testing.T, changes map[string]any) protocol.Assignment {
	t.Helper()
	var doc map[string]any
	if err := json.Unmarshal([]byte(blenderAssignment), &doc); err != nil {
		t.Fatal(err)
	}
	for k, v := range changes {
		doc[k] = v
	}
	data, _ := json.Marshal(doc)
	var a protocol.Assignment
	if err := json.Unmarshal(data, &a); err != nil {
		t.Fatal(err)
	}
	return a
}

func testConfig(t *testing.T) config.Config {
	return config.Config{
		BackendURL: "http://backend", ServerToken: "t", WorkDir: t.TempDir(), Capabilities: []string{"blender-render"},
		LogFlush: 50 * time.Millisecond, Sync: time.Hour, GangNetwork: "host", GangShmSize: "1g",
		InternetNetwork: "bridge", InternetUser: "1001:1001",
	}
}

type harness struct {
	config   config.Config
	backend  *fakeBackend
	runner   *fakeRunner
	transfer *fakeTransfer
}

func newHarness(t *testing.T, r *fakeRunner) *harness {
	return &harness{config: testConfig(t), backend: newBackend(), runner: r, transfer: &fakeTransfer{}}
}

func (h *harness) execution(a protocol.Assignment) *Execution {
	e := newExecution(a, deps{config: h.config, backend: h.backend, runner: h.runner, transfer: h.transfer, now: time.Now}, 1)
	e.retryDelay = time.Millisecond
	return e
}

// run executes a and fails the test after 5 s.
func (h *harness) run(t *testing.T, a protocol.Assignment) attempt.Phase {
	t.Helper()
	return runWithin(t, h.execution(a))
}

func runWithin(t *testing.T, e *Execution) attempt.Phase {
	t.Helper()
	done := make(chan attempt.Phase, 1)
	go func() {
		phase, err := e.Run()
		if err != nil {
			t.Error(err)
		}
		done <- phase
	}()
	select {
	case phase := <-done:
		return phase
	case <-time.After(5 * time.Second):
		t.Fatal("the attempt did not end")
		return ""
	}
}

func TestSuccessfulRenderReportsRunningProgressLogsAndUploads(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(0)})
	if phase := h.run(t, assignmentWith(t, nil)); phase != attempt.Succeeded {
		t.Fatalf("phase %s", phase)
	}
	if got := h.backend.statuses(7); !slices.Equal(got, []string{"RUNNING", "SUCCEEDED"}) {
		t.Fatalf("statuses %v", got)
	}
	var logged []string
	var progress []float64
	events := h.backend.allEvents()
	for _, e := range events[1 : len(events)-1] {
		logged = append(logged, e.event.LogLines...)
		if e.event.Progress != nil {
			progress = append(progress, *e.event.Progress)
		}
	}
	if !strings.HasPrefix(logged[0], "Fra:5") || !slices.Contains(logged, "Saved: frame 8") {
		t.Fatalf("logged %v", logged)
	}
	if progress[len(progress)-1] != 1.0 || !slices.IsSorted(progress) {
		t.Fatalf("progress %v", progress)
	}
	spec := h.runner.started()[0].spec
	if spec.Name != "xgpu-attempt-7" || spec.Env["XGPU_ATTEMPT_ID"] != "7" || !spec.GPU || spec.Slots != 1 {
		t.Fatalf("spec %+v", spec)
	}
	if spec.Mounts[0].Host != filepath.Join(h.config.WorkDir, "attempt-7", "work") || spec.Mounts[0].Container != "/work" {
		t.Fatalf("mounts %+v", spec.Mounts)
	}
	want := []string{"1/renders/job-1/frame_0005.png", "1/renders/job-1/frame_0006.png", "1/renders/job-1/frame_0007.png", "1/renders/job-1/frame_0008.png"}
	if got := h.transfer.keys(); !slices.Equal(got, want) {
		t.Fatalf("uploads %v", got)
	}
	if _, err := os.Stat(filepath.Join(h.config.WorkDir, "attempt-7")); !os.IsNotExist(err) {
		t.Fatal("the work dir was not cleaned up")
	}
}

func TestCPUTaskAsksForAContainerWithoutGPU(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(0)})
	h.run(t, assignmentWith(t, map[string]any{"requirements": map[string]any{"gpu": false}}))
	if h.runner.started()[0].spec.GPU {
		t.Fatal("a CPU task got a GPU")
	}
}

func TestEveryAttemptKnowsItsWorkRoot(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(0)})
	h.run(t, assignmentWith(t, nil))
	if root := h.runner.started()[0].spec.Env["XGPU_WORK_ROOT"]; root != protocol.ContainerWorkRoot {
		t.Fatalf("XGPU_WORK_ROOT = %q", root)
	}
}

func TestDeclaredSecretsReachTheContainerAsEnvironmentAndNeverItsCommandLine(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(0)})
	h.backend.secrets = map[string]protocol.Secret{"hf-token": {Version: 2, Kind: "token", Value: "s3cr3t"}}
	if phase := h.run(t, assignmentWith(t, map[string]any{"secret_refs": []string{"hf-token"}})); phase != attempt.Succeeded {
		t.Fatalf("phase %s", phase)
	}
	spec := h.runner.started()[0].spec
	if spec.SecretEnv["HF_TOKEN"] != "s3cr3t" || spec.Env["HF_TOKEN"] != "" {
		t.Fatalf("secret env %v / env %v", spec.SecretEnv, spec.Env)
	}
	for _, e := range h.backend.allEvents() {
		for _, line := range e.event.LogLines {
			if strings.Contains(line, "s3cr3t") {
				t.Fatal("a secret value was reported")
			}
		}
	}
}

func TestAnUnresolvableSecretFailsTheAttemptBeforeTheContainer(t *testing.T) {
	cases := map[string]func(*fakeBackend){
		"backend error": func(b *fakeBackend) { b.secretErr = &protocol.Error{Status: 404, Message: "secret gone"} },
		"missing":       func(b *fakeBackend) { b.secrets = map[string]protocol.Secret{} },
		"reserved name": func(b *fakeBackend) { b.secrets = map[string]protocol.Secret{"xgpu-rank": {Value: "9"}} },
	}
	for name, setup := range cases {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, runnerOf(script{}))
			setup(h.backend)
			ref := "hf-token"
			if name == "reserved name" {
				ref = "xgpu-rank"
			}
			if phase := h.run(t, assignmentWith(t, map[string]any{"secret_refs": []string{ref}})); phase != attempt.Failed {
				t.Fatalf("phase %s", phase)
			}
			if len(h.runner.started()) != 0 {
				t.Fatal("a container started without its secrets")
			}
		})
	}
}

func TestProgressIsBatchedAboutOncePerFlushInterval(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(20 * time.Millisecond)}) // 8 lines, ~0.16 s
	h.run(t, assignmentWith(t, nil))
	batches := 0
	for _, e := range h.backend.allEvents() {
		if e.event.Status == "" {
			batches++
		}
	}
	if batches < 2 || batches > 6 {
		t.Fatalf("%d progress events: not batched", batches)
	}
}

func TestNonZeroExitReportsFailedWithLogTailAndUploadsNothing(t *testing.T) {
	h := newHarness(t, runnerOf(script{lines: []string{"Fra:5", "CUDA error: out of memory"}, code: 1, files: map[string]string{"/work/out/x.png": ""}}))
	if phase := h.run(t, assignmentWith(t, nil)); phase != attempt.Failed {
		t.Fatalf("phase %s", phase)
	}
	events := h.backend.allEvents()
	final := events[len(events)-1].event
	if final.Status != "FAILED" || !strings.Contains(*final.Error, "exited with code 1") || !strings.Contains(*final.Error, "CUDA error: out of memory") {
		t.Fatalf("final %+v", final)
	}
	if len(h.transfer.keys()) != 0 {
		t.Fatal("a failed attempt uploaded outputs")
	}
}

func TestDownloadFailureFailsTheAttemptWithoutStartingAContainer(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	h.transfer.failDownload = true
	if phase := h.run(t, assignmentWith(t, nil)); phase != attempt.Failed {
		t.Fatalf("phase %s", phase)
	}
	events := h.backend.allEvents()
	if !strings.Contains(*events[len(events)-1].event.Error, "download failed") || len(h.runner.started()) != 0 {
		t.Fatal("expected a download failure before any container")
	}
}

func TestFullLogIsUploadedBeforeTheFinalStatus(t *testing.T) {
	for _, tc := range []struct {
		script script
		phase  attempt.Phase
	}{
		{script{lines: []string{"Fra:5", "Saved: frame 5"}}, attempt.Succeeded},
		{script{lines: []string{"Fra:5", "CUDA error: out of memory"}, code: 1}, attempt.Failed},
	} {
		h := newHarness(t, runnerOf(tc.script))
		eventsBeforeLog := -1
		h.transfer.onPut = func() { eventsBeforeLog = len(h.backend.allEvents()) }
		a := assignmentWith(t, map[string]any{"log": map[string]any{"upload": "http://storage/7.log?sig"}})
		if phase := h.run(t, a); phase != tc.phase {
			t.Fatalf("phase %s", phase)
		}
		if len(h.transfer.puts) != 1 || h.transfer.puts[0].content != strings.Join(tc.script.lines, "\n")+"\n" {
			t.Fatalf("puts %+v", h.transfer.puts)
		}
		if eventsBeforeLog != len(h.backend.allEvents())-1 {
			t.Fatal("the final status was not the first event after the log")
		}
	}
}

func TestFailedLogUploadDoesNotFailTheAttempt(t *testing.T) {
	h := newHarness(t, &fakeRunner{script: blender(0)})
	h.transfer.failPut = true
	a := assignmentWith(t, map[string]any{"log": map[string]any{"upload": "http://storage/7.log?sig"}})
	if phase := h.run(t, a); phase != attempt.Succeeded {
		t.Fatalf("phase %s", phase)
	}
}

func TestBackendStopAnswerStopsTheContainerAndSendsNoFinalStatus(t *testing.T) {
	h := newHarness(t, runnerOf(script{lines: []string{"Fra:5"}, hang: true}))
	h.backend.stopAfter = 2 // RUNNING accepted, the first log batch answered with stop
	a := assignmentWith(t, map[string]any{"log": map[string]any{"upload": "http://storage/7.log?sig"}})
	if phase := h.run(t, a); phase != attempt.Stopped {
		t.Fatalf("phase %s", phase)
	}
	if !h.runner.started()[0].wasStopped() || !slices.Equal(h.backend.statuses(7), []string{"RUNNING"}) {
		t.Fatal("expected a stopped container and no final status")
	}
	if len(h.transfer.puts) != 0 {
		t.Fatal("a stopped attempt uploaded its log")
	}
}

func TestStopWhileDownloadingAbortsBeforeTheContainer(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	h.transfer.block = true
	e := h.execution(assignmentWith(t, nil))
	go func() {
		time.Sleep(50 * time.Millisecond)
		e.Stop("cancelled by backend")
	}()
	if phase := runWithin(t, e); phase != attempt.Stopped {
		t.Fatalf("phase %s", phase)
	}
	if len(h.runner.started()) != 0 || !slices.Equal(h.backend.statuses(7), []string{"RUNNING"}) {
		t.Fatal("expected no container and no final status")
	}
}

func TestInvalidInputPathFailsTheAttempt(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	a := assignmentWith(t, map[string]any{"inputs": []any{map[string]any{"url": "http://s/x", "path": "/etc/passwd"}}})
	if phase := h.run(t, a); phase != attempt.Failed {
		t.Fatalf("phase %s", phase)
	}
	if !strings.Contains(*h.backend.allEvents()[0].event.Error, "outside /work") {
		t.Fatal("expected a path error")
	}
}

func TestAGangRunsOnTheGangNetworkAndBindsNCCLToTheOverlay(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	h.config.Address, h.config.NCCLSocketIfname = "10.0.0.2", "wg0"
	h.run(t, assignmentWith(t, map[string]any{"network": map[string]any{"mode": "site"}, "group_size": 2}))
	spec := h.runner.started()[0].spec
	if spec.Network != "host" || spec.ShmSize != "1g" || spec.Env["NCCL_SOCKET_IFNAME"] != "wg0" || spec.Env["GLOO_SOCKET_IFNAME"] != "wg0" {
		t.Fatalf("spec %+v", spec)
	}
}

func TestAGangOnANodeWithoutAnAddressFailsBeforeStarting(t *testing.T) {
	h := newHarness(t, runnerOf(script{}))
	if phase := h.run(t, assignmentWith(t, map[string]any{"network": map[string]any{"mode": "site"}})); phase != attempt.Failed {
		t.Fatalf("phase %s", phase)
	}
	if len(h.runner.started()) != 0 {
		t.Fatal("a container started")
	}
}

func TestAnInternetAttemptRunsOnlyWhereAllowedAndNeverAsRoot(t *testing.T) {
	internet := map[string]any{"network": map[string]any{"mode": "internet"}}
	h := newHarness(t, runnerOf(script{}))
	if phase := h.run(t, assignmentWith(t, internet)); phase != attempt.Failed || len(h.runner.started()) != 0 {
		t.Fatal("an internet attempt ran on a node that does not allow it")
	}
	h = newHarness(t, runnerOf(script{}))
	h.config.AllowInternet = true
	h.run(t, assignmentWith(t, internet))
	spec := h.runner.started()[0].spec
	if spec.Network != "bridge" || spec.User.String() != "1001:1001" || *spec.ReadOnly {
		t.Fatalf("spec %+v", spec)
	}
	h = newHarness(t, runnerOf(script{}))
	h.config.AllowInternet, h.config.InternetUser = true, "0"
	if phase := h.run(t, assignmentWith(t, internet)); phase != attempt.Failed {
		t.Fatal("an internet attempt ran as root")
	}
}

func TestCheckpointsAreUploadedWhileRunningAndNotAgainAtTheEnd(t *testing.T) {
	h := newHarness(t, runnerOf(script{
		earlyFiles: map[string]string{"/work/out/checkpoints/step_1.pt": "state"},
		lines:      []string{"step 1", "step 2", "step 3"},
		delay:      40 * time.Millisecond,
		files:      map[string]string{"/work/out/model.pt": "final"},
	}))
	h.config.Sync, h.config.SyncSettle = 20*time.Millisecond, 0
	a := assignmentWith(t, map[string]any{"outputs": map[string]any{
		"local_dir": "/work/out", "prefix": "p/", "sync_dirs": []string{"checkpoints"},
		"upload": map[string]any{"url": "http://s", "fields": map[string]any{}},
	}})
	if phase := h.run(t, a); phase != attempt.Succeeded {
		t.Fatalf("phase %s", phase)
	}
	if got := h.transfer.keys(); !slices.Equal(got, []string{"p/checkpoints/step_1.pt", "p/model.pt"}) {
		t.Fatalf("uploads %v", got)
	}
}

func TestAReplicaGetsItsRequestsAndItsAnswersAreSentBack(t *testing.T) {
	const id = "0b5c8b0e-6f0a-4c43-9a55-111111111111"
	h := newHarness(t, runnerOf(script{hang: true}))
	h.backend.queued = []protocol.Request{{ID: id, Input: json.RawMessage(`{"prompt":"hi"}`)}}
	a := assignmentWith(t, map[string]any{"relay": map[string]any{"requests": "/work/relay/requests", "responses": "/work/relay/responses"}})
	e := h.execution(a)
	work := filepath.Join(h.config.WorkDir, "attempt-7", "work", "relay")
	go func() { // the replica: answers the request it finds, then the endpoint is stopped
		request := filepath.Join(work, "requests", id+".json")
		for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
			if data, err := os.ReadFile(request); err == nil && string(data) == `{"prompt":"hi"}` {
				_ = os.WriteFile(filepath.Join(work, "responses", id+".json"), []byte(`{"output":"hello"}`), 0o644)
				break
			}
		}
		for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
			h.backend.mu.Lock()
			answered := len(h.backend.answers) > 0
			h.backend.mu.Unlock()
			if answered {
				break
			}
		}
		e.Stop("endpoint stopped")
	}()
	runWithin(t, e)
	if len(h.backend.answers) != 1 || h.backend.answers[0].ID != id || string(h.backend.answers[0].Output) != `"hello"` {
		t.Fatalf("answers %+v", h.backend.answers)
	}
}
