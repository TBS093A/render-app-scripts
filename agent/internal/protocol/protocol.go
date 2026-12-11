// Package protocol is agent protocol v1: the only package that knows the backend's wire format.
//
// It mirrors application_v2/xgpu/agent/api.py (xgpu-backend):
//
//	PUT  /agent/v1/self                     resources, capabilities, site, labels
//	POST /agent/v1/heartbeat                renews leases; returns new assignments and attempts to stop
//	POST /agent/v1/attempts/{id}/events     status / progress / log lines of one attempt
//	POST /agent/v1/attempts/{id}/requests   long poll: requests of an inference endpoint replica
//	POST /agent/v1/attempts/{id}/responses  answers of the replica
//
// Auth: "Authorization: Bearer <server token>" (the token returned by POST /servers).
//
// Nodes pull work, so they work behind NAT. An attempt the agent holds (queued or running) is
// listed in running_attempt_ids of every heartbeat: that renews its lease and stops the backend
// from handing it out again. Ids in cancel must be stopped (cancelled, lost, preempted,
// reassigned or unknown to the backend).
package protocol

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"sort"
	"strings"

	"github.com/TBS093A/xgpu-agent/agent/internal/pyenv"
)

const (
	APIPrefix = "/agent/v1"

	// ContainerWorkRoot is the container-side root shared with the host: every input path and
	// outputs.local_dir live under it (a convention of the workloads, not a protocol field).
	ContainerWorkRoot = "/work"

	// Limits enforced by the backend schema (AttemptEventSchema).
	MaxLogLinesPerEvent = 1000
	MaxErrorChars       = 10_000

	StatusRunning         = "RUNNING"
	StatusSucceeded       = "SUCCEEDED"
	StatusFailed          = "FAILED"
	StatusCheckpointSaved = "CHECKPOINT_SAVED"
)

// InputFile is a presigned GET and the absolute path inside the container.
type InputFile struct {
	URL  string `json:"url"`
	Path string `json:"path"`
}

// UploadTarget is a presigned POST policy: a multipart form with Fields plus "key" and "file".
type UploadTarget struct {
	URL    string            `json:"url"`
	Fields map[string]string `json:"fields"`
}

type Outputs struct {
	LocalDir string        `json:"local_dir"` // container path whose files are uploaded after success
	Prefix   string        `json:"prefix"`    // object key = prefix + path relative to LocalDir
	Upload   *UploadTarget `json:"upload"`
	// sub-directories of LocalDir uploaded while the container runs (e.g. training checkpoints)
	SyncDirs []string `json:"sync_dirs"`
}

// ProgressSpec says how log lines become progress 0..1. Kind "frame": group 1 of Pattern is a
// frame number in [FrameStart, FrameEnd]; "fraction": group 1 is 0..1; "percent": 0..100.
type ProgressSpec struct {
	Pattern    string `json:"pattern"`
	Kind       string `json:"kind"`
	FrameStart *int   `json:"frame_start"`
	FrameEnd   *int   `json:"frame_end"`
}

// Requirements of the task; the scheduler already matched them, the agent sizes the container by
// them (no GPU access for a CPU task).
type Requirements struct {
	GPU               bool     `json:"gpu"`
	GPUCount          int      `json:"gpu_count,omitempty"`
	MinGPUMemoryMB    int      `json:"min_gpu_memory_mb"`
	CPUCores          float64  `json:"cpu_cores,omitempty"`
	RAMMB             int      `json:"ram_mb,omitempty"`
	AcceleratorVendor string   `json:"accelerator_vendor,omitempty"`
	AcceleratorModels []string `json:"accelerator_models,omitempty"`
}

// Allocation is the exact hardware vector reserved by the scheduler for one attempt (R02).
type Allocation struct {
	GPUUUIDs []string `json:"gpu_uuids,omitempty"`
	CPUCores float64  `json:"cpu_cores,omitempty"`
	RAMMB    int      `json:"ram_mb,omitempty"`
}

// Network of an attempt that leaves the sandbox. Mode "site": a multi-node gang whose ranks reach
// each other over the site overlay. "internet": outbound access (ci-runner), if the node allows it.
type Network struct {
	Mode  string `json:"mode"`
	Ports []int  `json:"ports"`
}

// Relay makes the attempt an inference endpoint replica: the agent writes each claimed request
// into Requests as <id>.json and sends back the <id>.json answers the container writes into Responses.
type Relay struct {
	Requests  string `json:"requests"`
	Responses string `json:"responses"`
}

type Assignment struct {
	ProtocolVersion         int               `json:"protocol_version,omitempty"`
	AttemptID               int64             `json:"attempt_id"`
	JobID                   string            `json:"job_id"`
	TaskID                  int64             `json:"task_id"`
	WorkloadType            string            `json:"workload_type"`
	Image                   string            `json:"image"`
	Command                 []string          `json:"command"`
	Rank                    int               `json:"rank"`
	GroupSize               int               `json:"group_size"`
	LeaseSeconds            int               `json:"lease_seconds"`
	PresignExpiresInSeconds int               `json:"presign_expires_in_seconds,omitempty"`
	Requirements            Requirements      `json:"requirements"`
	Allocation              *Allocation       `json:"allocation,omitempty"`
	Env                     map[string]string `json:"env"`
	Inputs                  []InputFile       `json:"inputs"`
	Outputs                 Outputs           `json:"outputs"`
	Progress                *ProgressSpec     `json:"progress"`
	LogUpload               string            `json:"-"` // presigned PUT for the full container log
	Network                 *Network          `json:"network"`
	Relay                   *Relay            `json:"relay"`
	Traceparent             string            `json:"traceparent,omitempty"`
	// SecretRefs name the project secrets the job declared: names only, never values. The agent
	// resolves them with POST /attempts/{id}/secrets just before the container starts (G04).
	SecretRefs []string `json:"secret_refs,omitempty"`
	// Python is the environment the image would bring (AI workloads): a native runner builds it
	// (pyenv) and runs the command's python from it; the docker runner ignores it.
	Python *pyenv.Runtime `json:"python,omitempty"`
}

// Secret is one resolved project secret of an attempt. Its value is never logged.
type Secret struct {
	Version int    `json:"version"`
	Kind    string `json:"kind"`
	Value   string `json:"value"`
}

// SecretEnvName is the environment variable a secret reaches the container as: "hf-token" ->
// "HF_TOKEN" (upper case, every other character than a letter or digit becomes "_").
func SecretEnvName(name string) string {
	var b strings.Builder
	for _, r := range strings.ToUpper(name) {
		if (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

// ChildTraceparent derives a W3C traceparent with a fresh 8-byte span ID preserving the parent's trace ID and flags.
// Returns "" if parent is empty or not a valid W3C traceparent.
func ChildTraceparent(parent string) string {
	parts := strings.Split(strings.ToLower(strings.TrimSpace(parent)), "-")
	if len(parts) != 4 || len(parts[0]) != 2 || len(parts[1]) != 32 || len(parts[2]) != 16 || len(parts[3]) != 2 {
		return ""
	}
	if parts[0] == "ff" || parts[1] == strings.Repeat("0", 32) || parts[2] == strings.Repeat("0", 16) {
		return ""
	}
	for _, p := range parts {
		if _, err := hex.DecodeString(p); err != nil {
			return ""
		}
	}
	var raw [8]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return ""
	}
	spanID := hex.EncodeToString(raw[:])
	if spanID == strings.Repeat("0", 16) {
		spanID = "0000000000000001"
	}
	return "00-" + parts[1] + "-" + spanID + "-" + parts[3]
}

// TransferCredentials is the response of POST /attempts/{id}/transfer-refresh (T01).
type TransferCredentials struct {
	AttemptID        int64       `json:"attempt_id"`
	ExpiresInSeconds int         `json:"expires_in_seconds"`
	Inputs           []InputFile `json:"inputs"`
	Outputs          Outputs     `json:"outputs"`
	LogUpload        string      `json:"-"`
}

func (c *TransferCredentials) UnmarshalJSON(data []byte) error {
	type plain TransferCredentials
	raw := struct {
		*plain
		Log *struct {
			Upload string `json:"upload"`
		} `json:"log"`
	}{plain: (*plain)(c)}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if raw.Log != nil {
		c.LogUpload = raw.Log.Upload
	}
	return nil
}

// UnmarshalJSON applies the backend's defaults (a task needs a GPU unless it says otherwise,
// one-member groups, a 60 s lease) and drops empty optional blocks.
func (a *Assignment) UnmarshalJSON(data []byte) error {
	type plain Assignment
	raw := struct {
		*plain
		Requirements *Requirements `json:"requirements"`
		Log          *struct {
			Upload string `json:"upload"`
		} `json:"log"`
	}{plain: (*plain)(a)}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	a.Requirements = Requirements{GPU: true}
	if raw.Requirements != nil {
		a.Requirements = *raw.Requirements
		if !hasKey(data, "requirements", "gpu") {
			a.Requirements.GPU = true
		}
	}
	if raw.Log != nil {
		a.LogUpload = raw.Log.Upload
	}
	if a.GroupSize < 1 {
		a.GroupSize = 1
	}
	if a.LeaseSeconds <= 0 {
		a.LeaseSeconds = 60
	}
	if a.Env == nil {
		a.Env = map[string]string{}
	}
	if a.Progress != nil && a.Progress.Pattern == "" {
		a.Progress = nil
	}
	if a.Progress != nil && a.Progress.Kind == "" {
		a.Progress.Kind = "frame"
	}
	if a.Network != nil && a.Network.Mode == "" {
		a.Network = nil
	}
	if a.Relay != nil && (a.Relay.Requests == "" || a.Relay.Responses == "") {
		a.Relay = nil
	}
	return nil
}

// hasKey reports whether the object at data has data[outer][inner].
func hasKey(data []byte, outer, inner string) bool {
	var doc map[string]json.RawMessage
	var block map[string]json.RawMessage
	if json.Unmarshal(data, &doc) != nil || json.Unmarshal(doc[outer], &block) != nil {
		return false
	}
	_, ok := block[inner]
	return ok
}

// CheckpointDirective instructs the agent to gracefully flush a checkpoint before preemption/drain (T04).
type CheckpointDirective struct {
	AttemptID    int64  `json:"attempt_id"`
	GraceSeconds int    `json:"grace_seconds"`
	DeadlineAt   string `json:"deadline_at,omitempty"`
	Reason       string `json:"reason,omitempty"`
}

type HeartbeatResponse struct {
	Assignments              []Assignment          `json:"assignments"`
	Cancel                   []int64               `json:"cancel"`
	Checkpoint               []CheckpointDirective `json:"checkpoint,omitempty"`
	LifecycleState           string                `json:"lifecycle_state,omitempty"`
	HeartbeatIntervalSeconds float64               `json:"heartbeat_interval_seconds"`
	TasksLimit               *int                  `json:"tasks_limit"` // parallel attempts the owner allows; can change
}

// ShutdownResponse is returned by POST /agent/v1/shutdown (S05).
type ShutdownResponse struct {
	ServerID             int64   `json:"server_id"`
	LifecycleState       string  `json:"lifecycle_state"`
	CheckpointAttemptIDs []int64 `json:"checkpoint_attempt_ids"`
	GraceSeconds         int     `json:"grace_seconds"`
}

type SelfResponse struct {
	ServerID     int64    `json:"server_id"`
	Capabilities []string `json:"capabilities"`
	Site         *string  `json:"site"`
	TasksLimit   *int     `json:"tasks_limit"`
}

type EventResponse struct {
	Accepted bool   `json:"accepted"`
	Stop     bool   `json:"stop"`
	Status   string `json:"status"`
}

// Request of an inference endpoint: its id (a UUID) and the input JSON.
type Request struct {
	ID    string          `json:"id"`
	Input json.RawMessage `json:"input"`
}

type ClaimResponse struct {
	Requests []Request `json:"requests"`
	Stop     bool      `json:"stop"` // the attempt ended: no more requests come
	// CancelledRequestIDs are claimed requests whose client went away (SSE disconnect): the
	// replica should stop generating them.
	CancelledRequestIDs []string `json:"cancelled_request_ids,omitempty"`
}

// Chunk carries the tokens a replica generated so far for one streaming request (SSE). Done
// (or Error) closes the stream.
type Chunk struct {
	RequestID string   `json:"request_id"`
	Tokens    []string `json:"tokens"`
	Done      bool     `json:"done"`
	Error     *string  `json:"error,omitempty"`
}

// ChunkResponse: Accepted is false once the request was cancelled or finished.
type ChunkResponse struct {
	Accepted            bool     `json:"accepted"`
	CancelledRequestIDs []string `json:"cancelled_request_ids,omitempty"`
}

// Answer of a replica: Output, or Error when Error is not nil.
type Answer struct {
	ID     string          `json:"id"`
	Output json.RawMessage `json:"output,omitempty"`
	Error  *string         `json:"error,omitempty"`
}

// SelfPayload is the body of PUT /self. GPU entries need "memory" in MiB: the scheduler filters on it.
type SelfPayload struct {
	GPU          []map[string]any  `json:"gpu"`
	CPU          map[string]any    `json:"cpu"`
	RAM          string            `json:"ram"`
	Capabilities []string          `json:"capabilities"`
	Site         *string           `json:"site"`
	Labels       map[string]string `json:"labels"`
	Address      *string           `json:"address"`
	// AgentVersion (the release, e.g. 0.5.0) and Runner (docker | native) say what runs on the
	// node, so operators see an agent that was not updated.
	AgentVersion string `json:"agent_version,omitempty"`
	Runner       string `json:"runner,omitempty"`
}

type heartbeatPayload struct {
	RunningAttemptIDs []int64        `json:"running_attempt_ids"`
	Metrics           map[string]any `json:"metrics"`
}

// Event is the body of POST /attempts/{id}/events; nil fields are left out.
type Event struct {
	Status   string   `json:"status,omitempty"`
	Progress *float64 `json:"progress,omitempty"`
	LogLines []string `json:"log_lines,omitempty"`
	Error    *string  `json:"error,omitempty"`
}

// Normalized clamps the event to what the backend accepts.
func (e Event) Normalized() Event {
	if e.Progress != nil {
		p := min(1.0, max(0.0, *e.Progress))
		e.Progress = &p
	}
	if len(e.LogLines) > MaxLogLinesPerEvent {
		e.LogLines = e.LogLines[len(e.LogLines)-MaxLogLinesPerEvent:]
	}
	if e.Error != nil && len(*e.Error) > MaxErrorChars {
		tail := (*e.Error)[len(*e.Error)-MaxErrorChars:]
		e.Error = &tail
	}
	return e
}

func sortedIDs(ids []int64) []int64 {
	out := append([]int64{}, ids...)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}
