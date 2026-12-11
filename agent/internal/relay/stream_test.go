package relay

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/TBS093A/xgpu-agent/agent/internal/protocol"
)

func (b *backend) SendChunk(_ context.Context, _ int64, chunk protocol.Chunk) (protocol.ChunkResponse, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.chunkFailures > 0 {
		b.chunkFailures--
		return protocol.ChunkResponse{}, &protocol.Error{Status: 503, Message: "busy"}
	}
	b.chunks = append(b.chunks, chunk)
	cancelled := b.cancelled
	b.cancelled = nil
	return protocol.ChunkResponse{Accepted: true, CancelledRequestIDs: cancelled}, nil
}

func (b *backend) sentChunks() []protocol.Chunk {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.chunks)
}

func appendLines(t *testing.T, r *Relay, id string, lines ...string) {
	t.Helper()
	f, err := os.OpenFile(filepath.Join(r.ResponsesDir, id+chunksSuffix), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.WriteString(strings.Join(lines, "")); err != nil {
		t.Fatal(err)
	}
}

func tokensOf(chunks []protocol.Chunk) []string {
	var out []string
	for _, c := range chunks {
		out = append(out, c.Tokens...)
	}
	return out
}

func TestChunkLinesAreSentInOrderAndTheFileGoesOnDone(t *testing.T) {
	b := &backend{}
	r := newRelay(t, b)
	ctx := context.Background()
	appendLines(t, r, idA, `{"tokens":["He","llo"],"done":false}`+"\n", `{"tokens":[" wor`) // half a line waits
	if _, err := r.FlushStreams(ctx); err != nil {
		t.Fatal(err)
	}
	if got := tokensOf(b.sentChunks()); !slices.Equal(got, []string{"He", "llo"}) {
		t.Fatalf("first flush sent %q", got)
	}
	appendLines(t, r, idA, `ld"],"done":false}`+"\n", `{"tokens":[],"done":true}`+"\n")
	if _, err := r.FlushStreams(ctx); err != nil {
		t.Fatal(err)
	}
	chunks := b.sentChunks()
	if got := tokensOf(chunks); !slices.Equal(got, []string{"He", "llo", " world"}) {
		t.Fatalf("tokens %q", got)
	}
	last := chunks[len(chunks)-1]
	if !last.Done || last.RequestID != idA {
		t.Fatalf("the stream did not end: %+v", last)
	}
	if _, err := os.Stat(filepath.Join(r.ResponsesDir, idA+chunksSuffix)); !os.IsNotExist(err) {
		t.Fatalf("the finished stream file stays: %v", err)
	}
}

func TestALongLineIsSplitAndNothingIsSentTwiceAfterAFailure(t *testing.T) {
	b := &backend{}
	r := newRelay(t, b)
	ctx := context.Background()
	tokens := make([]string, 300)
	for i := range tokens {
		tokens[i] = "t"
	}
	appendLines(t, r, idA, `{"tokens":["`+strings.Join(tokens, `","`)+`"],"done":true,"error":"boom"}`+"\n")
	b.chunkFailures = 1
	if _, err := r.FlushStreams(ctx); err != nil { // the first chunk fails: nothing advances
		t.Fatal(err)
	}
	if len(b.sentChunks()) != 0 {
		t.Fatal("a failed chunk was recorded")
	}
	for range 3 {
		if _, err := r.FlushStreams(ctx); err != nil {
			t.Fatal(err)
		}
	}
	chunks := b.sentChunks()
	if len(chunks) != 2 || len(chunks[0].Tokens) != maxChunkTokens || len(chunks[1].Tokens) != 300-maxChunkTokens {
		t.Fatalf("chunks %d: %+v", len(chunks), chunks)
	}
	if chunks[0].Done || !chunks[1].Done || chunks[1].Error == nil || *chunks[1].Error != "boom" {
		t.Fatalf("only the last part ends the stream: %+v / %+v", chunks[0], chunks[1])
	}
}

func TestCancelledRequestsGetAMarkerOnlyWhileTheContainerHasThem(t *testing.T) {
	b := &backend{}
	r := newRelay(t, b)
	if !r.WriteRequest(request(idA, `{}`)) {
		t.Fatal("request not written")
	}
	r.Cancel([]string{idA, idB, "../escape"})
	if _, err := os.Stat(filepath.Join(r.RequestsDir, idA+cancelSuffix)); err != nil {
		t.Fatalf("no cancel marker for a request in progress: %v", err)
	}
	entries, _ := os.ReadDir(r.RequestsDir)
	if len(entries) != 2 {
		t.Fatalf("markers for unknown or unsafe ids: %v", entries)
	}
	if r.Waiting() != 1 {
		t.Fatalf("a marker counts as a waiting request: %d", r.Waiting())
	}
}

func TestCancellationsFromChunkAnswersReachTheContainer(t *testing.T) {
	b := &backend{}
	r := newRelay(t, b)
	r.WriteRequest(request(idB, `{}`))
	b.cancelled = []string{idB}
	appendLines(t, r, idA, `{"tokens":["x"],"done":false}`+"\n")
	if _, err := r.FlushStreams(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(r.RequestsDir, idB+cancelSuffix)); err != nil {
		t.Fatalf("cancel marker missing: %v", err)
	}
}

func TestAnAnswerWaitsForTheTokensWrittenBeforeIt(t *testing.T) {
	b := &backend{}
	r := newRelay(t, b)
	appendLines(t, r, idA, `{"tokens":["a"],"done":true}`+"\n")
	_ = os.WriteFile(filepath.Join(r.ResponsesDir, idA+".json"), []byte(`{"output":{"text":"a"}}`), 0o644)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { done <- r.answer(ctx) }() // the answer loop alone: no stream loop running
	waitFor(t, func() bool { b.mu.Lock(); defer b.mu.Unlock(); return len(b.answers) == 1 })
	cancel()
	<-done
	if got := tokensOf(b.sentChunks()); !slices.Equal(got, []string{"a"}) {
		t.Fatalf("the tokens did not go first: %q", got)
	}
}
