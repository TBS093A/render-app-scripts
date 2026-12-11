package protocol

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestChildTraceparentAndAssignmentUnmarshal(t *testing.T) {
	parent := "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
	child := ChildTraceparent(parent)
	if child == "" {
		t.Fatalf("expected non-empty child traceparent")
	}
	parts := strings.Split(child, "-")
	if len(parts) != 4 || parts[0] != "00" || parts[1] != "4bf92f3577b34da6a3ce929d0e0e4736" || parts[3] != "01" {
		t.Fatalf("unexpected child traceparent format: %q", child)
	}
	if parts[2] == "00f067aa0ba902b7" || len(parts[2]) != 16 {
		t.Fatalf("expected fresh 16-hex child span ID, got %q", parts[2])
	}
	if got := ChildTraceparent("invalid"); got != "" {
		t.Fatalf("expected empty string for invalid traceparent, got %q", got)
	}

	raw := `{"attempt_id":7,"job_id":"j1","task_id":3,"workload_type":"blender-render","traceparent":"` + parent + `"}`
	var a Assignment
	if err := json.Unmarshal([]byte(raw), &a); err != nil {
		t.Fatalf("unmarshal assignment: %v", err)
	}
	if a.Traceparent != parent {
		t.Fatalf("expected assignment.Traceparent=%q, got %q", parent, a.Traceparent)
	}
}

func TestClientPropagatesTraceparentHeader(t *testing.T) {
	expectedTP := "00-4bf92f3577b34da6a3ce929d0e0e4736-1122334455667788-01"
	var gotHeader string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotHeader = r.Header.Get("traceparent")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"accepted":true,"stop":false,"status":"RUNNING"}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "tok", 5*time.Second)
	ctx := WithTraceparent(context.Background(), expectedTP)
	resp, err := client.SendEvent(ctx, 42, Event{Status: StatusRunning})
	if err != nil {
		t.Fatalf("SendEvent failed: %v", err)
	}
	if !resp.Accepted {
		t.Fatalf("expected accepted=true")
	}
	if gotHeader != expectedTP {
		t.Fatalf("expected traceparent header %q, got %q", expectedTP, gotHeader)
	}
}
