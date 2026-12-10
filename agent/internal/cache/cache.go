// Package cache implements an agent-local, content-addressed artifact cache (Stage T1: D03).
//
// Design invariants (per D03):
//   - Content-addressed by SHA-256 digest: a second job using the same model/dataset version
//     reuses the verified local blob without re-downloading.
//   - Atomic staging + SHA-256 verification: incomplete or corrupted downloads are discarded and
//     never promoted into the cache.
//   - Tenant authorization: private artifacts are reused only by authorized project tenants.
//   - Pin-safe LRU eviction: garbage collection respects MaxBytes disk limits and NEVER deletes
//     blobs currently mounted by active job attempts.
package cache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

var (
	// ErrChecksumMismatch indicates downloaded content did not match the declared SHA-256 digest.
	ErrChecksumMismatch = errors.New("artifact checksum mismatch")
	// ErrUnauthorizedTenant indicates the requesting project is not permitted to reuse a private blob.
	ErrUnauthorizedTenant = errors.New("tenant not authorized to access cached artifact")
	// ErrCacheFullPinned indicates disk budget cannot be met because remaining blobs are actively mounted.
	ErrCacheFullPinned = errors.New("cache disk budget exceeded by actively mounted artifacts")
)

// Fetcher downloads raw artifact bytes for a cache miss.
type Fetcher func(ctx context.Context, w io.Writer) error

// AcquireRequest describes a versioned artifact requested by an attempt.
type AcquireRequest struct {
	Digest         string // 64-char hex or "sha256:<hex>"
	ProjectID      int
	Public         bool
	AllowedTenants []int
}

// EntryMeta captures metadata for a verified cached artifact.
type EntryMeta struct {
	Digest         string
	Path           string
	SizeBytes      int64
	Public         bool
	AllowedTenants map[int]struct{}
	LastAccessed   time.Time
	ActivePins     int
}

// MountLease represents an active mount pin preventing GC from evicting the blob.
type MountLease struct {
	cache    *ArtifactCache
	Digest   string
	Path     string
	Hit      bool
	released bool
	mu       sync.Mutex
}

// Release unpins the artifact so future GC passes may evict it if space is needed.
func (l *MountLease) Release() {
	l.mu.Lock()
	if l.released {
		l.mu.Unlock()
		return
	}
	l.released = true
	l.mu.Unlock()

	l.cache.unpin(l.Digest)
}

// Stats summarizes cache disk usage and hit/miss counters.
type Stats struct {
	TotalBytes int64
	MaxBytes   int64
	Entries    int
	Pinned     int
	Hits       int64
	Misses     int64
	Evictions  int64
}

// ArtifactCache manages verified local model/dataset blobs with tenant scoping and LRU eviction.
type ArtifactCache struct {
	rootDir    string
	blobsDir   string
	stagingDir string
	maxBytes   int64
	nowFn      func() time.Time

	mu        sync.Mutex
	entries   map[string]*EntryMeta
	usedBytes int64
	hits      int64
	misses    int64
	evictions int64
}

// New initializes a content-addressed ArtifactCache rooted at rootDir with disk limit maxBytes.
func New(rootDir string, maxBytes int64) (*ArtifactCache, error) {
	if maxBytes <= 0 {
		return nil, fmt.Errorf("maxBytes must be positive, got %d", maxBytes)
	}
	blobsDir := filepath.Join(rootDir, "blobs")
	stagingDir := filepath.Join(rootDir, "staging")
	if err := os.MkdirAll(blobsDir, 0o750); err != nil {
		return nil, fmt.Errorf("create blobs dir: %w", err)
	}
	if err := os.MkdirAll(stagingDir, 0o750); err != nil {
		return nil, fmt.Errorf("create staging dir: %w", err)
	}
	return &ArtifactCache{
		rootDir:    rootDir,
		blobsDir:   blobsDir,
		stagingDir: stagingDir,
		maxBytes:   maxBytes,
		nowFn:      time.Now,
		entries:    make(map[string]*EntryMeta),
	}, nil
}

func normalizeDigest(raw string) (string, error) {
	d := strings.TrimSpace(strings.ToLower(raw))
	d = strings.TrimPrefix(d, "sha256:")
	if len(d) != 64 {
		return "", fmt.Errorf("invalid sha256 digest length: %q", raw)
	}
	if _, err := hex.DecodeString(d); err != nil {
		return "", fmt.Errorf("invalid hex sha256 digest: %w", err)
	}
	return d, nil
}

func (e *EntryMeta) authorized(projectID int) bool {
	if e.Public {
		return true
	}
	_, ok := e.AllowedTenants[projectID]
	return ok
}

// Acquire returns a pinned MountLease for the requested artifact, downloading and verifying on miss.
func (c *ArtifactCache) Acquire(ctx context.Context, req AcquireRequest, fetch Fetcher) (*MountLease, error) {
	digest, err := normalizeDigest(req.Digest)
	if err != nil {
		return nil, err
	}

	c.mu.Lock()
	if meta, ok := c.entries[digest]; ok {
		if !meta.authorized(req.ProjectID) {
			c.mu.Unlock()
			return nil, fmt.Errorf("%w: project %d cannot read %s", ErrUnauthorizedTenant, req.ProjectID, digest)
		}
		meta.ActivePins++
		meta.LastAccessed = c.nowFn()
		c.hits++
		lease := &MountLease{cache: c, Digest: digest, Path: meta.Path, Hit: true}
		c.mu.Unlock()
		return lease, nil
	}
	c.misses++
	c.mu.Unlock()

	if fetch == nil {
		return nil, errors.New("fetcher is required on cache miss")
	}

	// Stream into isolated staging file and compute SHA-256 concurrently.
	tmpFile, err := os.CreateTemp(c.stagingDir, digest+"-*.tmp")
	if err != nil {
		return nil, fmt.Errorf("create staging file: %w", err)
	}
	tmpPath := tmpFile.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpPath)
		}
	}()

	hasher := sha256.New()
	mw := io.MultiWriter(tmpFile, hasher)
	if err := fetch(ctx, mw); err != nil {
		_ = tmpFile.Close()
		return nil, fmt.Errorf("fetch artifact: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return nil, fmt.Errorf("sync staging file: %w", err)
	}
	stat, err := tmpFile.Stat()
	if err != nil {
		_ = tmpFile.Close()
		return nil, fmt.Errorf("stat staging file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return nil, fmt.Errorf("close staging file: %w", err)
	}

	actualDigest := hex.EncodeToString(hasher.Sum(nil))
	if actualDigest != digest {
		return nil, fmt.Errorf("%w: expected %s got %s", ErrChecksumMismatch, digest, actualDigest)
	}

	size := stat.Size()
	blobPath := filepath.Join(c.blobsDir, digest)

	c.mu.Lock()
	defer c.mu.Unlock()

	// Double-check if another goroutine finished fetching the same digest concurrently.
	if existing, ok := c.entries[digest]; ok {
		if !existing.authorized(req.ProjectID) {
			return nil, fmt.Errorf("%w: project %d cannot read %s", ErrUnauthorizedTenant, req.ProjectID, digest)
		}
		existing.ActivePins++
		existing.LastAccessed = c.nowFn()
		return &MountLease{cache: c, Digest: digest, Path: existing.Path, Hit: true}, nil
	}

	if err := c.evictLocked(size); err != nil {
		return nil, err
	}
	if err := os.Rename(tmpPath, blobPath); err != nil {
		return nil, fmt.Errorf("commit verified blob: %w", err)
	}
	cleanupTmp = false

	allowed := make(map[int]struct{}, len(req.AllowedTenants)+1)
	allowed[req.ProjectID] = struct{}{}
	for _, tid := range req.AllowedTenants {
		allowed[tid] = struct{}{}
	}
	meta := &EntryMeta{
		Digest:         digest,
		Path:           blobPath,
		SizeBytes:      size,
		Public:         req.Public,
		AllowedTenants: allowed,
		LastAccessed:   c.nowFn(),
		ActivePins:     1,
	}
	c.entries[digest] = meta
	c.usedBytes += size
	return &MountLease{cache: c, Digest: digest, Path: blobPath, Hit: false}, nil
}

// Prefetch warms a blob into the cache without leaving it mounted.
func (c *ArtifactCache) Prefetch(ctx context.Context, req AcquireRequest, fetch Fetcher) error {
	lease, err := c.Acquire(ctx, req, fetch)
	if err != nil {
		return err
	}
	lease.Release()
	return nil
}

// GrantTenant adds another authorized project to an existing verified cache entry.
func (c *ArtifactCache) GrantTenant(rawDigest string, projectID int) error {
	digest, err := normalizeDigest(rawDigest)
	if err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	meta, ok := c.entries[digest]
	if !ok {
		return os.ErrNotExist
	}
	meta.AllowedTenants[projectID] = struct{}{}
	return nil
}

// Evict removes unpinned LRU entries until usedBytes + incomingBytes <= maxBytes.
func (c *ArtifactCache) evictLocked(incomingBytes int64) error {
	if incomingBytes > c.maxBytes {
		return fmt.Errorf("%w: artifact size %d exceeds cache capacity %d", ErrCacheFullPinned, incomingBytes, c.maxBytes)
	}
	if c.usedBytes+incomingBytes <= c.maxBytes {
		return nil
	}

	candidates := make([]*EntryMeta, 0, len(c.entries))
	for _, m := range c.entries {
		if m.ActivePins == 0 {
			candidates = append(candidates, m)
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].LastAccessed.Before(candidates[j].LastAccessed)
	})

	for _, victim := range candidates {
		if c.usedBytes+incomingBytes <= c.maxBytes {
			break
		}
		_ = os.Remove(victim.Path)
		delete(c.entries, victim.Digest)
		c.usedBytes -= victim.SizeBytes
		c.evictions++
	}

	if c.usedBytes+incomingBytes > c.maxBytes {
		return fmt.Errorf("%w: need %d bytes, used %d / %d", ErrCacheFullPinned, incomingBytes, c.usedBytes, c.maxBytes)
	}
	return nil
}

func (c *ArtifactCache) unpin(digest string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if meta, ok := c.entries[digest]; ok && meta.ActivePins > 0 {
		meta.ActivePins--
	}
}

// Stats returns a point-in-time snapshot of cache utilization and counters.
func (c *ArtifactCache) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	pinned := 0
	for _, m := range c.entries {
		if m.ActivePins > 0 {
			pinned++
		}
	}
	return Stats{
		TotalBytes: c.usedBytes,
		MaxBytes:   c.maxBytes,
		Entries:    len(c.entries),
		Pinned:     pinned,
		Hits:       c.hits,
		Misses:     c.misses,
		Evictions:  c.evictions,
	}
}
