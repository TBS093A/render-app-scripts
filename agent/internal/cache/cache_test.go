package cache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"testing"
	"time"
)

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestD03CacheHitAvoidsRedownloadAndEnforcesTenantAuth(t *testing.T) {
	c, err := New(t.TempDir(), 1024*1024)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	payload := []byte("model-weights-v1-tensor-payload")
	digest := sha256Hex(payload)

	downloads := 0
	fetch := func(_ context.Context, w io.Writer) error {
		downloads++
		_, err := w.Write(payload)
		return err
	}

	// First job downloads and pins
	l1, err := c.Acquire(context.Background(), AcquireRequest{Digest: "sha256:" + digest, ProjectID: 10}, fetch)
	if err != nil {
		t.Fatalf("first Acquire: %v", err)
	}
	if l1.Hit || downloads != 1 {
		t.Fatalf("expected cache miss with 1 download, got hit=%v downloads=%d", l1.Hit, downloads)
	}

	// Second job in same project reuses cached blob with zero downloads
	l2, err := c.Acquire(context.Background(), AcquireRequest{Digest: digest, ProjectID: 10}, fetch)
	if err != nil {
		t.Fatalf("second Acquire: %v", err)
	}
	if !l2.Hit || downloads != 1 {
		t.Fatalf("expected cache hit with 1 total download, got hit=%v downloads=%d", l2.Hit, downloads)
	}

	// Unauthorized tenant cannot reuse private cached model
	_, err = c.Acquire(context.Background(), AcquireRequest{Digest: digest, ProjectID: 99}, fetch)
	if !errors.Is(err, ErrUnauthorizedTenant) {
		t.Fatalf("expected ErrUnauthorizedTenant, got %v", err)
	}

	l1.Release()
	l2.Release()
}

func TestD03IncompleteOrCorruptedDownloadIsNeverCommitted(t *testing.T) {
	c, err := New(t.TempDir(), 1024*1024)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	expected := sha256Hex([]byte("expected-full-weights"))

	// Interrupted download returns error and leaves zero cached entries
	_, err = c.Acquire(context.Background(), AcquireRequest{Digest: expected, ProjectID: 1}, func(_ context.Context, w io.Writer) error {
		_, _ = w.Write([]byte("partial-bytes"))
		return errors.New("network reset")
	})
	if err == nil {
		t.Fatal("expected error for interrupted download")
	}

	// Corrupted checksum is rejected and never committed
	_, err = c.Acquire(context.Background(), AcquireRequest{Digest: expected, ProjectID: 1}, func(_ context.Context, w io.Writer) error {
		_, err := w.Write([]byte("corrupted-weights"))
		return err
	})
	if !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("expected ErrChecksumMismatch, got %v", err)
	}

	if st := c.Stats(); st.Entries != 0 || st.TotalBytes != 0 {
		t.Fatalf("corrupted/partial artifacts must never remain in cache: %+v", st)
	}
}

func TestD03LRUEvictionProtectsActivelyMountedBlobs(t *testing.T) {
	// Disk limit fits 2 blobs of 100 bytes each (200 bytes total).
	c, err := New(t.TempDir(), 200)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	c.nowFn = func() time.Time {
		now = now.Add(time.Second)
		return now
	}

	blobA := make([]byte, 100)
	blobA[0] = 1
	blobB := make([]byte, 100)
	blobB[0] = 2
	blobC := make([]byte, 100)
	blobC[0] = 3

	writeBlob := func(data []byte) Fetcher {
		return func(_ context.Context, w io.Writer) error {
			_, err := w.Write(data)
			return err
		}
	}

	// Mount blobA (pinned!) and blobB (released -> evictable).
	leaseA, err := c.Acquire(context.Background(), AcquireRequest{Digest: sha256Hex(blobA), ProjectID: 1, Public: true}, writeBlob(blobA))
	if err != nil {
		t.Fatalf("Acquire A: %v", err)
	}
	leaseB, err := c.Acquire(context.Background(), AcquireRequest{Digest: sha256Hex(blobB), ProjectID: 1, Public: true}, writeBlob(blobB))
	if err != nil {
		t.Fatalf("Acquire B: %v", err)
	}
	leaseB.Release()

	// Acquiring blobC must evict unpinned blobB (newer) rather than pinned blobA (older)!
	leaseC, err := c.Acquire(context.Background(), AcquireRequest{Digest: sha256Hex(blobC), ProjectID: 1, Public: true}, writeBlob(blobC))
	if err != nil {
		t.Fatalf("Acquire C: %v", err)
	}
	if _, statErr := os.Stat(leaseA.Path); statErr != nil {
		t.Fatalf("pinned blobA must still exist on disk: %v", statErr)
	}
	if _, statErr := os.Stat(leaseB.Path); !os.IsNotExist(statErr) {
		t.Fatalf("evicted blobB should be removed from disk, statErr=%v", statErr)
	}

	// While both A and C are pinned (200/200 bytes), acquiring another 100B blob fails with ErrCacheFullPinned
	blobD := make([]byte, 100)
	blobD[0] = 4
	_, err = c.Acquire(context.Background(), AcquireRequest{Digest: sha256Hex(blobD), ProjectID: 1, Public: true}, writeBlob(blobD))
	if !errors.Is(err, ErrCacheFullPinned) {
		t.Fatalf("expected ErrCacheFullPinned when all entries pinned, got %v", err)
	}

	leaseA.Release()
	leaseC.Release()
}
