package relay

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
)

const (
	chunksSuffix   = ".chunks.jsonl"
	cancelSuffix   = ".cancel"
	maxChunkTokens = 256 // per call, as the backend accepts
)

// streamState is how far a <id>.chunks.jsonl file was sent on.
type streamState struct {
	offset int64 // bytes of complete lines sent
	skip   int   // tokens of the line at offset already sent (a line longer than one chunk)
}

// streamLine is one complete JSON line the container appended.
type streamLine struct {
	end    int64 // offset just after the line
	tokens []string
	done   bool
	err    *string
}

// Cancel tells the container to stop generating the given requests: an <id>.cancel marker next to
// a request it still works on (the container removes both once it answered).
func (r *Relay) Cancel(ids []string) {
	for _, id := range ids {
		if !requestID.MatchString(id) {
			continue
		}
		if _, err := os.Stat(filepath.Join(r.RequestsDir, id+".json")); err != nil {
			continue // already answered, or never claimed by this replica
		}
		if err := os.WriteFile(filepath.Join(r.RequestsDir, id+cancelSuffix), nil, 0o644); err != nil {
			slog.Warn("cancel marker not written", "attempt", r.AttemptID, "request", id, "error", err)
		}
	}
}

func (r *Relay) stream(ctx context.Context) error {
	for ctx.Err() == nil {
		sent, err := r.FlushStreams(ctx)
		if err != nil {
			return err
		}
		if !sent {
			sleep(ctx, r.Poll)
		}
	}
	return nil
}

// FlushStreams sends every complete chunk line written so far. The answer loop calls it before it
// sends answers, so the tokens of a request always reach the backend before its final answer.
// It reports whether anything was sent; the error is an auth error only.
func (r *Relay) FlushStreams(ctx context.Context) (bool, error) {
	r.streamMu.Lock()
	defer r.streamMu.Unlock()
	if r.streams == nil {
		r.streams = map[string]streamState{}
	}
	paths, _ := filepath.Glob(filepath.Join(r.ResponsesDir, "*"+chunksSuffix))
	sort.Strings(paths)
	seen := make(map[string]bool, len(paths))
	sent := false
	for _, path := range paths {
		seen[path] = true
		id := strings.TrimSuffix(filepath.Base(path), chunksSuffix)
		if !requestID.MatchString(id) {
			continue
		}
		some, err := r.flushStream(ctx, path, id)
		if err != nil {
			return sent, err
		}
		sent = sent || some
	}
	for path := range r.streams {
		if !seen[path] {
			delete(r.streams, path)
		}
	}
	return sent, nil
}

func (r *Relay) flushStream(ctx context.Context, path, id string) (bool, error) {
	state := r.streams[path]
	lines, err := readStreamLines(path, state.offset)
	if err != nil {
		slog.Warn("stream unreadable", "attempt", r.AttemptID, "request", id, "error", err)
		return false, nil
	}
	sent := false
	for len(lines) > 0 {
		chunk, next, taken := nextChunk(id, lines, state)
		if len(chunk.Tokens) > 0 || chunk.Done || chunk.Error != nil {
			delivered, err := r.sendChunk(ctx, chunk)
			if err != nil || !delivered {
				return sent, err
			}
			sent = true
		}
		state, lines = next, lines[taken:]
		r.streams[path] = state
		if chunk.Done {
			_ = os.Remove(path)
			delete(r.streams, path)
			return sent, nil
		}
	}
	return sent, nil
}

// nextChunk packs the tokens of the next lines into one chunk of at most maxChunkTokens. It
// returns the chunk, the state once it is sent, and how many lines it used up completely. A done
// or error line ends the chunk, so that it closes the stream.
func nextChunk(id string, lines []streamLine, state streamState) (protocol.Chunk, streamState, int) {
	chunk := protocol.Chunk{RequestID: id, Tokens: []string{}}
	taken := 0
	for taken < len(lines) {
		line := lines[taken]
		tokens := line.tokens[min(state.skip, len(line.tokens)):]
		room := maxChunkTokens - len(chunk.Tokens)
		if len(tokens) > room {
			if len(chunk.Tokens) == 0 { // a line longer than a chunk: send part of it
				chunk.Tokens = append(chunk.Tokens, tokens[:room]...)
				state.skip += room
			}
			return chunk, state, taken
		}
		chunk.Tokens = append(chunk.Tokens, tokens...)
		state = streamState{offset: line.end}
		taken++
		if line.done || line.err != nil {
			chunk.Done, chunk.Error = line.done, line.err
			break
		}
	}
	return chunk, state, taken
}

// sendChunk reports whether the chunk is dealt with: sent, or refused for good (it is then
// dropped rather than sent forever). The error is an auth error only.
func (r *Relay) sendChunk(ctx context.Context, chunk protocol.Chunk) (bool, error) {
	resp, err := r.Backend.SendChunk(ctx, r.AttemptID, chunk)
	if err == nil {
		r.Cancel(resp.CancelledRequestIDs)
		return true, nil
	}
	if protocol.IsAuth(err) {
		return false, err
	}
	status := protocol.StatusOf(err)
	if status < 400 || status >= 500 || status == 429 {
		if ctx.Err() == nil {
			slog.Warn("sending a chunk failed", "attempt", r.AttemptID, "request", chunk.RequestID, "error", err)
		}
		return false, nil
	}
	slog.Warn("chunk rejected", "attempt", r.AttemptID, "request", chunk.RequestID, "error", err)
	return true, nil
}

// readStreamLines parses the complete lines after offset; a line still being written waits. An
// unreadable line is skipped.
func readStreamLines(path string, offset int64) ([]streamLine, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if _, err := file.Seek(offset, io.SeekStart); err != nil {
		return nil, err
	}
	data, err := io.ReadAll(file)
	if err != nil {
		return nil, err
	}
	var lines []streamLine
	pos := offset
	for {
		end := bytes.IndexByte(data, '\n')
		if end < 0 {
			return lines, nil
		}
		raw := data[:end]
		data = data[end+1:]
		pos += int64(end) + 1
		var record struct {
			Tokens []string `json:"tokens"`
			Done   bool     `json:"done"`
			Error  *string  `json:"error"`
		}
		if len(bytes.TrimSpace(raw)) > 0 && json.Unmarshal(raw, &record) != nil {
			slog.Warn("unreadable chunk line skipped", "path", path)
		}
		lines = append(lines, streamLine{end: pos, tokens: record.Tokens, done: record.Done, err: record.Error})
	}
}
