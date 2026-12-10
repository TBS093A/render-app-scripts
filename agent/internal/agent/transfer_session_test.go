package agent

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
	"github.com/TBS093A/render-app-scripts/agent/internal/transfer"
)

type expiringTransfer struct {
	mu       sync.Mutex
	clock    func() time.Time
	uploaded map[string]string
	logs     []string
}

func (t *expiringTransfer) checkExpiry(raw string) error {
	exp, err := time.Parse(time.RFC3339, raw)
	if err != nil {
		return nil
	}
	if t.clock().After(exp) {
		return &transfer.HTTPStatusError{Status: http.StatusForbidden}
	}
	return nil
}

func (t *expiringTransfer) Download(_ context.Context, url, dest string) error {
	if url == "http://storage.invalid/expired" {
		return &transfer.HTTPStatusError{Status: http.StatusForbidden}
	}
	return os.WriteFile(dest, []byte("downloaded"), 0o644)
}

func (t *expiringTransfer) Upload(_ context.Context, target protocol.UploadTarget, key, source string) error {
	if err := t.checkExpiry(target.Fields["x-exp"]); err != nil {
		return err
	}
	data, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.uploaded == nil {
		t.uploaded = map[string]string{}
	}
	t.uploaded[key] = string(data)
	return nil
}

func (t *expiringTransfer) Put(_ context.Context, url, source string) error {
	if url == "http://storage.invalid/expired-log" {
		return &transfer.HTTPStatusError{Status: http.StatusForbidden}
	}
	data, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.logs = append(t.logs, string(data))
	return nil
}

type fakeRefreshProvider struct {
	mu    sync.Mutex
	calls int
	clock func() time.Time
	err   error
}

func (p *fakeRefreshProvider) RefreshTransfer(_ context.Context, attemptID int64) (protocol.TransferCredentials, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calls++
	if p.err != nil {
		return protocol.TransferCredentials{}, p.err
	}
	freshExp := p.clock().Add(time.Hour).Format(time.RFC3339)
	return protocol.TransferCredentials{
		AttemptID:        attemptID,
		ExpiresInSeconds: 3600,
		Outputs: protocol.Outputs{
			Upload: &protocol.UploadTarget{
				URL:    "http://storage.invalid/bucket",
				Fields: map[string]string{"x-exp": freshExp},
			},
		},
		LogUpload: "http://storage.invalid/fresh-log",
	}, nil
}

func TestTransferSessionRefreshesOnExpiredSignatureAndCompletesWithoutDataLoss(t *testing.T) {
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	initialExp := now.Add(time.Hour).Format(time.RFC3339)
	assignment := protocol.Assignment{
		AttemptID: 99,
		Outputs: protocol.Outputs{
			Prefix: "u/jobs/j/",
			Upload: &protocol.UploadTarget{
				URL:    "http://storage.invalid/bucket",
				Fields: map[string]string{"x-exp": initialExp},
			},
		},
		LogUpload: "http://storage.invalid/expired-log",
	}

	tr := &expiringTransfer{clock: clock}
	provider := &fakeRefreshProvider{clock: clock}
	session := newTransferSession(assignment, provider, tr, clock)

	tmp := t.TempDir()
	ckpt := filepath.Join(tmp, "ckpt.pt")
	finalModel := filepath.Join(tmp, "model.bin")
	logFile := filepath.Join(tmp, "attempt.log")
	_ = os.WriteFile(ckpt, []byte("checkpoint-v1"), 0o644)
	_ = os.WriteFile(finalModel, []byte("final-weights"), 0o644)
	_ = os.WriteFile(logFile, []byte("training complete"), 0o644)

	// Advance clock past TTL -> upload hits HTTP 403 -> TransferSession refreshes and retries cleanly.
	now = now.Add(2 * time.Hour)
	if err := session.Upload(context.Background(), "u/jobs/j/checkpoints/ckpt.pt", ckpt); err != nil {
		t.Fatalf("checkpoint upload after TTL failed: %v", err)
	}
	if err := session.Upload(context.Background(), "u/jobs/j/model.bin", finalModel); err != nil {
		t.Fatalf("final output upload failed: %v", err)
	}
	if err := session.PutLog(context.Background(), logFile); err != nil {
		t.Fatalf("log upload failed: %v", err)
	}

	if provider.calls != 1 {
		t.Fatalf("expected 1 refresh call, got %d", provider.calls)
	}
	if tr.uploaded["u/jobs/j/checkpoints/ckpt.pt"] != "checkpoint-v1" || tr.uploaded["u/jobs/j/model.bin"] != "final-weights" {
		t.Fatalf("missing uploaded artifacts: %+v", tr.uploaded)
	}
	if len(tr.logs) != 1 || tr.logs[0] != "training complete" {
		t.Fatalf("missing uploaded log: %+v", tr.logs)
	}
}

func TestTransferSessionRejectsRefreshWhenLeaseExpired(t *testing.T) {
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	assignment := protocol.Assignment{
		AttemptID: 100,
		Outputs: protocol.Outputs{
			Upload: &protocol.UploadTarget{
				URL:    "http://storage.invalid/bucket",
				Fields: map[string]string{"x-exp": now.Add(-time.Minute).Format(time.RFC3339)},
			},
		},
	}
	tr := &expiringTransfer{clock: clock}
	provider := &fakeRefreshProvider{
		clock: clock,
		err:   &protocol.Error{Status: http.StatusConflict, Message: "Attempt lease has expired"},
	}
	session := newTransferSession(assignment, provider, tr, clock)

	file := filepath.Join(t.TempDir(), "out.bin")
	_ = os.WriteFile(file, []byte("data"), 0o644)

	err := session.Upload(context.Background(), "k/out.bin", file)
	if err == nil || protocol.StatusOf(err) != http.StatusConflict {
		t.Fatalf("expected 409 conflict on expired lease refresh, got %v", err)
	}
}
