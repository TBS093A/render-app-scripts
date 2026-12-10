// Package transfer moves files over presigned URLs: download with GET, upload with a presigned
// POST form, the full log with a presigned PUT.
package transfer

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/protocol"
)

// HTTPStatusError is returned when object storage rejects a request with HTTP >= 300.
type HTTPStatusError struct {
	Status int
}

func (e *HTTPStatusError) Error() string { return fmt.Sprintf("HTTP %d", e.Status) }

// IsAuthOrExpired reports whether err indicates an expired or rejected presigned signature (401/403).
func IsAuthOrExpired(err error) bool {
	var statusErr *HTTPStatusError
	return errors.As(err, &statusErr) && (statusErr.Status == http.StatusUnauthorized || statusErr.Status == http.StatusForbidden)
}

type Transfer interface {
	Download(ctx context.Context, url, dest string) error
	Upload(ctx context.Context, target protocol.UploadTarget, key, source string) error
	Put(ctx context.Context, url, source string) error
}

// FormFields are the policy fields plus the object key ("key" wins over a ${filename} template).
func FormFields(target protocol.UploadTarget, key string) map[string]string {
	fields := make(map[string]string, len(target.Fields)+1)
	for k, v := range target.Fields {
		fields[k] = v
	}
	fields["key"] = key
	return fields
}

type HTTP struct {
	Client  *http.Client
	Retries int
}

func NewHTTP() *HTTP {
	return &HTTP{Client: &http.Client{Timeout: 10 * time.Minute}, Retries: 3}
}

// retry runs send until it succeeds, fails with a 4xx, or used up the retries.
func (t *HTTP) retry(ctx context.Context, what string, send func() (*http.Response, error)) error {
	var err error
	for try := 1; try <= t.Retries; try++ {
		var resp *http.Response
		resp, err = send()
		if err == nil {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
			resp.Body.Close()
			if resp.StatusCode < 300 {
				return nil
			}
			err = &HTTPStatusError{Status: resp.StatusCode}
			if resp.StatusCode < 500 {
				break
			}
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if try < t.Retries {
			slog.Warn("transfer failed, retrying", "what", what, "error", err)
		}
	}
	return fmt.Errorf("%s failed: %w", what, err)
}

func (t *HTTP) Download(ctx context.Context, url, dest string) error {
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}
	partial := dest + ".part"
	what := "download of " + filepath.Base(dest)
	for try := 1; ; try++ {
		err := t.download(ctx, url, partial)
		if err == nil {
			return os.Rename(partial, dest)
		}
		var statusErr *HTTPStatusError
		if try >= t.Retries || ctx.Err() != nil || (errors.As(err, &statusErr) && statusErr.Status < 500) {
			_ = os.Remove(partial)
			return fmt.Errorf("%s failed: %w", what, err)
		}
		slog.Warn("transfer failed, retrying", "what", what, "error", err)
	}
}

func (t *HTTP) download(ctx context.Context, url, partial string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := t.Client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		return &HTTPStatusError{Status: resp.StatusCode}
	}
	file, err := os.Create(partial)
	if err != nil {
		return err
	}
	if _, err = io.Copy(file, resp.Body); err != nil {
		file.Close()
		return err
	}
	return file.Close()
}

func (t *HTTP) Upload(ctx context.Context, target protocol.UploadTarget, key, source string) error {
	fields := FormFields(target, key)
	return t.retry(ctx, "upload of "+key, func() (*http.Response, error) {
		file, err := os.Open(source)
		if err != nil {
			return nil, err
		}
		defer file.Close()
		info, err := file.Stat()
		if err != nil {
			return nil, err
		}
		head, tail, contentType, err := formParts(fields, filepath.Base(source))
		if err != nil {
			return nil, err
		}
		body := io.MultiReader(bytes.NewReader(head), file, bytes.NewReader(tail))
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, target.URL, body)
		if err != nil {
			return nil, err
		}
		// a known length: S3 refuses a chunked POST
		req.ContentLength = int64(len(head)) + info.Size() + int64(len(tail))
		req.Header.Set("Content-Type", contentType)
		return t.Client.Do(req)
	})
}

// formParts is the multipart form around the file: the fields first, then the file's header
// (head), and the closing boundary (tail). S3/MinIO need the file as the last part.
func formParts(fields map[string]string, filename string) (head, tail []byte, contentType string, err error) {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	keys := make([]string, 0, len(fields))
	for k := range fields {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if err = mw.WriteField(k, fields[k]); err != nil {
			return
		}
	}
	if _, err = mw.CreateFormFile("file", filename); err != nil {
		return
	}
	head = append([]byte{}, buf.Bytes()...)
	buf.Reset()
	if err = mw.Close(); err != nil {
		return
	}
	return head, buf.Bytes(), mw.FormDataContentType(), nil
}

func (t *HTTP) Put(ctx context.Context, url, source string) error {
	return t.retry(ctx, "upload of "+filepath.Base(source), func() (*http.Response, error) {
		file, err := os.Open(source)
		if err != nil {
			return nil, err
		}
		defer file.Close()
		info, err := file.Stat()
		if err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPut, url, file)
		if err != nil {
			return nil, err
		}
		req.ContentLength = info.Size()
		return t.Client.Do(req)
	})
}
