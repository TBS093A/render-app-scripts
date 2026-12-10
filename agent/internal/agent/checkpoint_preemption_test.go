package agent

import (
	"context"
	"slices"
	"testing"

	"github.com/TBS093A/render-app-scripts/agent/internal/attempt"
	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
	"github.com/TBS093A/render-app-scripts/agent/internal/workspace"
)

func TestHeartbeatCheckpointDirectiveFlushesSyncDirsManifestLastAndReportsCheckpointSaved(t *testing.T) {
	h := newHarness(t, runnerOf(script{
		earlyFiles: map[string]string{
			"/work/out/checkpoints/gen-000001/manifest.json":                `{"generation":1,"status":"COMMITTED"}`,
			"/work/out/checkpoints/gen-000001/checkpoint-10/weights.bin":    "weights-data",
			"/work/out/checkpoints/gen-000001/checkpoint-10/optimizer.bin":  "opt-data",
		},
		lines: []string{"Progress:250"},
		hang:  true,
	}))
	assignment := assignmentWith(t, map[string]any{
		"attempt_id": 7,
		"outputs": map[string]any{
			"local_dir": "/work/out",
			"prefix":    "1/jobs/j7/",
			"upload":    map[string]any{"url": "http://s3.local/up", "fields": map[string]string{}},
			"sync_dirs": []string{"checkpoints"},
		},
	})
	h.backend.respond(heartbeat(nil, assignment))
	a := newAgent(h)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- a.Run(ctx) }()

	eventually(t, "attempt 7 running", func() bool { return a.phaseOf(7) == attempt.Running })

	// Backend delivers graceful checkpoint directive via heartbeat (T04)
	h.backend.respond(protocol.HeartbeatResponse{
		Checkpoint: []protocol.CheckpointDirective{
			{AttemptID: 7, GraceSeconds: 30, Reason: "preempted by owner"},
		},
		HeartbeatIntervalSeconds: 0.02,
	})
	eventually(t, "attempt 7 released", func() bool { return len(a.held()) == 0 })
	stop()
	if err := <-done; err != nil {
		t.Fatal(err)
	}

	// Final status must be CHECKPOINT_SAVED (not FAILED or silent)
	if got := h.backend.statuses(7); !slices.Equal(got, []string{"RUNNING", "CHECKPOINT_SAVED"}) {
		t.Fatalf("attempt 7 statuses: got %v, want [RUNNING CHECKPOINT_SAVED]", got)
	}

	// All checkpoint files must have been uploaded, with manifest.json LAST (T03)
	wantKeys := []string{
		"1/jobs/j7/checkpoints/gen-000001/checkpoint-10/optimizer.bin",
		"1/jobs/j7/checkpoints/gen-000001/checkpoint-10/weights.bin",
		"1/jobs/j7/checkpoints/gen-000001/manifest.json",
	}
	if got := h.transfer.keys(); !slices.Equal(got, wantKeys) {
		t.Fatalf("uploaded checkpoint keys: got %v, want %v", got, wantKeys)
	}
}

func TestControlledShutdownCheckpointsSyncDirWorkloadInsteadOfFailing(t *testing.T) {
	h := newHarness(t, runnerOf(script{
		earlyFiles: map[string]string{
			"/work/out/checkpoints/gen-000001/shard.pt":      "tensor",
			"/work/out/checkpoints/gen-000001/manifest.json": `{"generation":1,"status":"COMMITTED"}`,
		},
		lines: []string{"Progress:500"},
		hang:  true,
	}))
	assignment := assignmentWith(t, map[string]any{
		"attempt_id": 9,
		"outputs": map[string]any{
			"local_dir": "/work/out",
			"prefix":    "1/jobs/j9/",
			"upload":    map[string]any{"url": "http://s3.local/up", "fields": map[string]string{}},
			"sync_dirs": []string{"checkpoints"},
		},
	})
	h.backend.respond(heartbeat(nil, assignment))
	a := newAgent(h)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- a.Run(ctx) }()

	eventually(t, "attempt 9 running", func() bool { return a.phaseOf(9) == attempt.Running })
	stop()
	if err := <-done; err != nil {
		t.Fatal(err)
	}

	if got := h.backend.statuses(9); !slices.Equal(got, []string{"RUNNING", "CHECKPOINT_SAVED"}) {
		t.Fatalf("attempt 9 controlled shutdown statuses: got %v, want [RUNNING CHECKPOINT_SAVED]", got)
	}
}

func TestOrderSyncFilesManifestLast(t *testing.T) {
	in := []workspace.Synced{
		{File: workspace.File{Name: "checkpoints/gen-000001/manifest.json"}},
		{File: workspace.File{Name: "checkpoints/gen-000001/b.bin"}},
		{File: workspace.File{Name: "checkpoints/gen-000001/a.bin"}},
	}
	got := orderSyncFilesManifestLast(in)
	want := []string{
		"checkpoints/gen-000001/a.bin",
		"checkpoints/gen-000001/b.bin",
		"checkpoints/gen-000001/manifest.json",
	}
	for i := range want {
		if got[i].Name != want[i] {
			t.Fatalf("position %d: got %q, want %q (all=%v)", i, got[i].Name, want[i], got)
		}
	}
}
