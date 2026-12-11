package protocol

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

const assignmentJSON = `{
	"attempt_id": 7, "job_id": "job-1", "task_id": 3, "workload_type": "blender-render",
	"image": "img", "command": ["blender"], "env": {"A": "1"},
	"inputs": [{"url": "http://s/scene", "path": "/work/in/scene.blend"}],
	"outputs": {"local_dir": "/work/out", "prefix": "p/", "sync_dirs": ["ckpt"],
		"upload": {"url": "http://s", "fields": {"policy": "p"}}},
	"progress": {"pattern": "Fra:(\\d+)", "frame_start": 5, "frame_end": 8},
	"log": {"upload": "http://s/7.log"},
	"network": {"mode": "site", "ports": [29512]},
	"relay": {"requests": "/work/q", "responses": "/work/r"}
}`

func TestAssignmentParsingAndDefaults(t *testing.T) {
	var a Assignment
	if err := json.Unmarshal([]byte(assignmentJSON), &a); err != nil {
		t.Fatal(err)
	}
	if !a.Requirements.GPU || a.GroupSize != 1 || a.LeaseSeconds != 60 { // the backend's defaults
		t.Fatalf("%+v", a)
	}
	if a.Progress.Kind != "frame" || *a.Progress.FrameStart != 5 || a.LogUpload != "http://s/7.log" {
		t.Fatalf("%+v %+v", a.Progress, a.LogUpload)
	}
	if a.Network.Mode != "site" || a.Network.Ports[0] != 29512 || a.Outputs.SyncDirs[0] != "ckpt" || a.Relay.Responses != "/work/r" {
		t.Fatalf("%+v", a)
	}
	var cpu Assignment
	_ = json.Unmarshal([]byte(`{"attempt_id": 1, "requirements": {"gpu": false}, "progress": null, "network": {}, "relay": {"requests": "/work/q"}}`), &cpu)
	if cpu.Requirements.GPU || cpu.Progress != nil || cpu.Network != nil || cpu.Relay != nil {
		t.Fatalf("%+v", cpu)
	}
}

func TestEventRespectsTheBackendLimits(t *testing.T) {
	progress, long := 1.7, strings.Repeat("x", 20_000)
	lines := make([]string, 1500)
	for i := range lines {
		lines[i] = string(rune('a' + i%26))
	}
	e := Event{Progress: &progress, LogLines: lines, Error: &long}.Normalized()
	if *e.Progress != 1 || len(e.LogLines) != MaxLogLinesPerEvent || e.LogLines[999] != lines[1499] || len(*e.Error) != MaxErrorChars {
		t.Fatal("not clamped")
	}
	body, _ := json.Marshal(Event{Status: StatusRunning})
	if string(body) != `{"status":"RUNNING"}` {
		t.Fatal(string(body))
	}
}

// backend answers each path with a status and a body, and records the requests.
func backend(t *testing.T, answers map[string]struct {
	status int
	body   string
}) (*Client, *[]string) {
	var seen []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if r.Header.Get("Authorization") != "Bearer token" {
			t.Errorf("auth header %q", r.Header.Get("Authorization"))
		}
		seen = append(seen, r.Method+" "+r.URL.Path+" "+string(body))
		answer := answers[r.URL.Path]
		w.WriteHeader(answer.status)
		_, _ = w.Write([]byte(answer.body))
	}))
	t.Cleanup(server.Close)
	return NewClient(server.URL+"/", "token", 5*time.Second), &seen
}

type answer = struct {
	status int
	body   string
}

func TestClientCallsAndAnswers(t *testing.T) {
	client, seen := backend(t, map[string]answer{
		"/agent/v1/heartbeat":           {200, `{"assignments": [` + assignmentJSON + `], "cancel": [3], "heartbeat_interval_seconds": 2, "tasks_limit": 4}`},
		"/agent/v1/self":                {200, `{"server_id": 9, "capabilities": ["x"], "site": "lab", "tasks_limit": 2}`},
		"/agent/v1/attempts/7/events":   {409, `{"detail": "illegal"}`},
		"/agent/v1/attempts/8/events":   {500, `boom`},
		"/agent/v1/attempts/7/requests": {200, `{"requests": [{"id": "r", "input": {"a": 1}}], "stop": true}`},
	})
	ctx := context.Background()
	hb, err := client.Heartbeat(ctx, []int64{5, 2}, map[string]any{"cpu_percent": 1})
	if err != nil || *hb.TasksLimit != 4 || hb.Cancel[0] != 3 || hb.Assignments[0].AttemptID != 7 {
		t.Fatalf("%+v %v", hb, err)
	}
	if (*seen)[0] != `POST /agent/v1/heartbeat {"running_attempt_ids":[2,5],"metrics":{"cpu_percent":1}}` {
		t.Fatal((*seen)[0])
	}
	me, err := client.UpdateSelf(ctx, SelfPayload{Capabilities: []string{"x"}})
	if err != nil || me.ServerID != 9 || *me.TasksLimit != 2 {
		t.Fatalf("%+v %v", me, err)
	}
	// 404 and 409: not our attempt any more -> stop
	if resp, err := client.SendEvent(ctx, 7, Event{Status: StatusRunning}); err != nil || !resp.Stop {
		t.Fatalf("%+v %v", resp, err)
	}
	if _, err := client.SendEvent(ctx, 8, Event{}); StatusOf(err) != 500 {
		t.Fatalf("%v", err)
	}
	claim, err := client.ClaimRequests(ctx, 7, 2, time.Second)
	if err != nil || !claim.Stop || string(claim.Requests[0].Input) != `{"a": 1}` {
		t.Fatalf("%+v %v", claim, err)
	}
}

func TestStreamingChunksSecretsAndCancellations(t *testing.T) {
	client, seen := backend(t, map[string]answer{
		"/agent/v1/attempts/7/requests": {200, `{"requests": [], "cancelled_request_ids": ["c1"], "stop": false}`},
		"/agent/v1/attempts/7/chunks":   {200, `{"accepted": true, "cancelled": false, "cancelled_request_ids": ["c2"]}`},
		"/agent/v1/attempts/7/secrets":  {200, `{"attempt_id": 7, "secrets": {"hf-token": {"version": 3, "kind": "token", "value": "v"}}}`},
	})
	ctx := context.Background()
	claim, err := client.ClaimRequests(ctx, 7, 1, time.Second)
	if err != nil || len(claim.CancelledRequestIDs) != 1 || claim.CancelledRequestIDs[0] != "c1" {
		t.Fatalf("%+v %v", claim, err)
	}
	resp, err := client.SendChunk(ctx, 7, Chunk{RequestID: "r"})
	if err != nil || !resp.Accepted || resp.CancelledRequestIDs[0] != "c2" {
		t.Fatalf("%+v %v", resp, err)
	}
	if (*seen)[1] != `POST /agent/v1/attempts/7/chunks {"request_id":"r","tokens":[],"done":false}` {
		t.Fatal((*seen)[1])
	}
	secrets, err := client.ResolveSecrets(ctx, 7)
	if err != nil || secrets["hf-token"].Value != "v" || secrets["hf-token"].Version != 3 {
		t.Fatalf("%+v %v", secrets, err)
	}
	for name, want := range map[string]string{"hf-token": "HF_TOKEN", "db.pass/2": "DB_PASS_2", "Ok9": "OK9"} {
		if got := SecretEnvName(name); got != want {
			t.Errorf("SecretEnvName(%q) = %q, want %q", name, got, want)
		}
	}
}

func TestA401IsAnAuthError(t *testing.T) {
	client, _ := backend(t, map[string]answer{"/agent/v1/heartbeat": {401, ""}})
	if _, err := client.Heartbeat(context.Background(), nil, nil); !IsAuth(err) {
		t.Fatal(err)
	}
}
