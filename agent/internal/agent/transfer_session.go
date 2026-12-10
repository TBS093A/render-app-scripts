package agent

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
	"github.com/TBS093A/render-app-scripts/agent/internal/transfer"
)

// CredentialProvider refreshes attempt-scoped transfer URLs and upload policies (T01).
type CredentialProvider interface {
	RefreshTransfer(ctx context.Context, attemptID int64) (protocol.TransferCredentials, error)
}

// TransferSession wraps a Transfer adapter with automatic credential refresh for long-running
// attempts: proactively before TTL expiry and reactively when object storage returns 401/403
// (expired presigned signature).
type TransferSession struct {
	attemptID int64
	provider  CredentialProvider
	transfer  transfer.Transfer
	now       func() time.Time

	mu        sync.Mutex
	inputs    []protocol.InputFile
	upload    *protocol.UploadTarget
	logUpload string
	issuedAt  time.Time
	ttl       time.Duration
}

func newTransferSession(
	a protocol.Assignment,
	provider CredentialProvider,
	tr transfer.Transfer,
	now func() time.Time,
) *TransferSession {
	if now == nil {
		now = time.Now
	}
	var ttl time.Duration
	if a.PresignExpiresInSeconds > 0 {
		ttl = time.Duration(a.PresignExpiresInSeconds) * time.Second
	}
	inputs := append([]protocol.InputFile(nil), a.Inputs...)
	var upload *protocol.UploadTarget
	if a.Outputs.Upload != nil {
		cp := *a.Outputs.Upload
		upload = &cp
	}
	return &TransferSession{
		attemptID: a.AttemptID,
		provider:  provider,
		transfer:  tr,
		now:       now,
		inputs:    inputs,
		upload:    upload,
		logUpload: a.LogUpload,
		issuedAt:  now(),
		ttl:       ttl,
	}
}

func (s *TransferSession) HasUpload() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.upload != nil
}

func (s *TransferSession) HasLogUpload() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.logUpload != ""
}

func (s *TransferSession) maybeRefreshProactively(ctx context.Context) {
	s.mu.Lock()
	shouldRefresh := s.ttl > 0 && s.now().Sub(s.issuedAt) >= (s.ttl*3)/4
	s.mu.Unlock()
	if shouldRefresh {
		if err := s.Refresh(ctx); err != nil {
			slog.Warn("proactive transfer credential refresh failed", "attempt", s.attemptID, "error", err)
		}
	}
}

// Refresh fetches fresh presigned URLs/policies for this attempt from the backend.
func (s *TransferSession) Refresh(ctx context.Context) error {
	if s.provider == nil {
		return errors.New("transfer credential provider is not configured")
	}
	creds, err := s.provider.RefreshTransfer(ctx, s.attemptID)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(creds.Inputs) > 0 {
		s.inputs = append([]protocol.InputFile(nil), creds.Inputs...)
	}
	if creds.Outputs.Upload != nil {
		cp := *creds.Outputs.Upload
		s.upload = &cp
	}
	if creds.LogUpload != "" {
		s.logUpload = creds.LogUpload
	}
	s.issuedAt = s.now()
	if creds.ExpiresInSeconds > 0 {
		s.ttl = time.Duration(creds.ExpiresInSeconds) * time.Second
	}
	slog.Info("refreshed transfer credentials", "attempt", s.attemptID, "ttl_seconds", creds.ExpiresInSeconds)
	return nil
}

func (s *TransferSession) Download(ctx context.Context, index int, fallbackURL, dest string) error {
	s.maybeRefreshProactively(ctx)
	url := s.inputURL(index, fallbackURL)
	err := s.transfer.Download(ctx, url, dest)
	if err == nil || !transfer.IsAuthOrExpired(err) {
		return err
	}
	if refreshErr := s.Refresh(ctx); refreshErr != nil {
		return refreshErr
	}
	return s.transfer.Download(ctx, s.inputURL(index, fallbackURL), dest)
}

func (s *TransferSession) Upload(ctx context.Context, key, source string) error {
	s.maybeRefreshProactively(ctx)
	target := s.uploadTarget()
	if target == nil {
		return errors.New("container produced outputs but the assignment has no upload target")
	}
	err := s.transfer.Upload(ctx, *target, key, source)
	if err == nil || !transfer.IsAuthOrExpired(err) {
		return err
	}
	if refreshErr := s.Refresh(ctx); refreshErr != nil {
		return refreshErr
	}
	refreshed := s.uploadTarget()
	if refreshed == nil {
		return errors.New("refreshed transfer credentials have no upload target")
	}
	return s.transfer.Upload(ctx, *refreshed, key, source)
}

func (s *TransferSession) PutLog(ctx context.Context, source string) error {
	s.maybeRefreshProactively(ctx)
	url := s.currentLogURL()
	if url == "" {
		return nil
	}
	err := s.transfer.Put(ctx, url, source)
	if err == nil || !transfer.IsAuthOrExpired(err) {
		return err
	}
	if refreshErr := s.Refresh(ctx); refreshErr != nil {
		return refreshErr
	}
	refreshed := s.currentLogURL()
	if refreshed == "" {
		return err
	}
	return s.transfer.Put(ctx, refreshed, source)
}

func (s *TransferSession) inputURL(index int, fallback string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if index >= 0 && index < len(s.inputs) && s.inputs[index].URL != "" {
		return s.inputs[index].URL
	}
	return fallback
}

func (s *TransferSession) uploadTarget() *protocol.UploadTarget {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.upload == nil {
		return nil
	}
	cp := *s.upload
	return &cp
}

func (s *TransferSession) currentLogURL() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.logUpload
}
