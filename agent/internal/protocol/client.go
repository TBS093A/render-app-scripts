package protocol

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Error is a failed call. Status is the HTTP status, 0 for a transport error (no answer).
type Error struct {
	Status  int
	Message string
}

func (e *Error) Error() string { return e.Message }

// ErrAuth (401): the server token is wrong or the server was deleted. Retrying will not help.
var ErrAuth = errors.New("server token rejected (401)")

// IsAuth reports whether err is (or wraps) ErrAuth.
func IsAuth(err error) bool { return errors.Is(err, ErrAuth) }

// StatusOf returns the HTTP status of a protocol error, 0 when there was no answer.
func StatusOf(err error) int {
	var e *Error
	if errors.As(err, &e) {
		return e.Status
	}
	return 0
}

// Client talks to /agent/v1 with the server token.
type Client struct {
	base  string
	token string
	http  *http.Client
}

func NewClient(baseURL, token string, timeout time.Duration) *Client {
	return &Client{
		base:  strings.TrimRight(baseURL, "/") + APIPrefix,
		token: token,
		http:  &http.Client{Timeout: timeout},
	}
}

type traceparentCtxKey struct{}

// WithTraceparent attaches a W3C traceparent value to ctx so Client requests propagate it.
func WithTraceparent(ctx context.Context, traceparent string) context.Context {
	if traceparent == "" {
		return ctx
	}
	return context.WithValue(ctx, traceparentCtxKey{}, traceparent)
}

// TraceparentFromContext extracts the W3C traceparent stored by WithTraceparent, if any.
func TraceparentFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if v, ok := ctx.Value(traceparentCtxKey{}).(string); ok {
		return v
	}
	return ""
}

func (c *Client) call(ctx context.Context, method, path string, body, out any) error {
	payload, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Content-Type", "application/json")
	if tp := TraceparentFromContext(ctx); tp != "" {
		req.Header.Set("traceparent", tp)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return &Error{Message: fmt.Sprintf("%s %s: %v", method, path, err)}
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return &Error{Message: fmt.Sprintf("%s %s: %v", method, path, err)}
	}
	if resp.StatusCode == http.StatusUnauthorized {
		return ErrAuth
	}
	if resp.StatusCode >= 400 {
		text := string(data)
		if len(text) > 500 {
			text = text[:500]
		}
		return &Error{Status: resp.StatusCode, Message: fmt.Sprintf("%s %s -> %d: %s", method, path, resp.StatusCode, text)}
	}
	if out == nil {
		return nil
	}
	if err := json.Unmarshal(data, out); err != nil {
		return &Error{Status: resp.StatusCode, Message: fmt.Sprintf("%s %s: bad answer: %v", method, path, err)}
	}
	return nil
}

func (c *Client) UpdateSelf(ctx context.Context, payload SelfPayload) (SelfResponse, error) {
	var out SelfResponse
	err := c.call(ctx, http.MethodPut, "/self", payload, &out)
	return out, err
}

func (c *Client) Heartbeat(ctx context.Context, running []int64, metrics map[string]any) (HeartbeatResponse, error) {
	var out HeartbeatResponse
	if running == nil {
		running = []int64{}
	}
	err := c.call(ctx, http.MethodPost, "/heartbeat", heartbeatPayload{sortedIDs(running), metrics}, &out)
	if out.HeartbeatIntervalSeconds <= 0 {
		out.HeartbeatIntervalSeconds = 15
	}
	if out.TasksLimit != nil && *out.TasksLimit < 1 {
		one := 1
		out.TasksLimit = &one
	}
	return out, err
}

// SendEvent reports on an attempt. 404 (not our attempt any more) and 409 (illegal transition)
// both mean: stop working on it.
func (c *Client) SendEvent(ctx context.Context, attemptID int64, event Event) (EventResponse, error) {
	var out EventResponse
	err := c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/events", attemptID), event.Normalized(), &out)
	if status := StatusOf(err); status == http.StatusNotFound || status == http.StatusConflict {
		return EventResponse{Stop: true}, nil
	}
	return out, err
}

// ClaimRequests long-polls for the requests of an endpoint replica (answers within wait).
func (c *Client) ClaimRequests(ctx context.Context, attemptID int64, limit int, wait time.Duration) (ClaimResponse, error) {
	var out ClaimResponse
	body := map[string]any{"limit": limit, "wait_seconds": wait.Seconds()}
	err := c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/requests", attemptID), body, &out)
	return out, err
}

func (c *Client) SendAnswers(ctx context.Context, attemptID int64, answers []Answer) error {
	body := map[string]any{"answers": answers}
	return c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/responses", attemptID), body, nil)
}

// SendChunk streams the tokens a replica generated for a request since the last chunk.
func (c *Client) SendChunk(ctx context.Context, attemptID int64, chunk Chunk) (ChunkResponse, error) {
	var out ChunkResponse
	if chunk.Tokens == nil {
		chunk.Tokens = []string{}
	}
	err := c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/chunks", attemptID), chunk, &out)
	return out, err
}

// ResolveSecrets fetches the values of the secrets the attempt's job declared (secret_refs).
func (c *Client) ResolveSecrets(ctx context.Context, attemptID int64) (map[string]Secret, error) {
	var out struct {
		Secrets map[string]Secret `json:"secrets"`
	}
	err := c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/secrets", attemptID), map[string]any{}, &out)
	return out.Secrets, err
}

// RefreshTransfer obtains fresh short-lived presigned transfer URLs/policies for an active attempt (T01).
func (c *Client) RefreshTransfer(ctx context.Context, attemptID int64) (TransferCredentials, error) {
	var out TransferCredentials
	err := c.call(ctx, http.MethodPost, fmt.Sprintf("/attempts/%d/transfer-refresh", attemptID), map[string]any{}, &out)
	return out, err
}

// RequestShutdown notifies the backend of a controlled agent stop so active attempts can checkpoint (S05).
func (c *Client) RequestShutdown(ctx context.Context, graceSeconds int, reason string) (ShutdownResponse, error) {
	var out ShutdownResponse
	body := map[string]any{"grace_seconds": graceSeconds, "reason": reason}
	err := c.call(ctx, http.MethodPost, "/shutdown", body, &out)
	return out, err
}
