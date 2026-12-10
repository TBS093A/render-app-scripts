// Package config reads the agent's settings from environment variables (see README). Parsing
// only; "auto" values are resolved against the host in sandbox.BuildPolicy. How many attempts run
// in parallel is not configured here: it is the server's tasks_limit in the backend.
package config

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

type Config struct {
	BackendURL   string
	ServerToken  string
	Capabilities []string
	Site         string
	Labels       map[string]string
	// where the other nodes of the site reach this one (overlay IP, e.g. WireGuard); without it
	// the node never joins a multi-node gang
	Address      string
	WorkDir      string
	LogFlush     time.Duration
	KeepWorkDirs bool
	// execution mode: docker (containers, default for VPS/K8s) | native (direct host process, no Docker) | auto
	Runner      string
	NativeTools map[string]string
	// container sandbox (see sandbox.Policy)
	Docker           string
	GPUs             string // auto | none | all | value of --gpus, e.g. "device=0"
	ContainerUser    string // auto | uid[:gid]
	ContainerNetwork string
	SlotCPUs         float64 // 0: host CPUs split between slots
	SlotMemoryMB     int     // 0: host RAM split between slots
	PidsLimit        int
	DockerExtraArgs  []string
	// multi-node gangs (network mode "site"): their container network and /dev/shm (NCCL)
	GangNetwork      string
	GangShmSize      string
	NCCLSocketIfname string // NIC of the site overlay for NCCL/gloo (e.g. wg0)
	// network mode "internet" (ci-runner): refused unless the operator allows it
	AllowInternet   bool
	InternetNetwork string
	InternetUser    string        // uid of ghcr.io/actions/actions-runner (owns /home/runner)
	Sync            time.Duration // how often outputs.sync_dirs are uploaded while a container runs
	SyncSettle      time.Duration // a synced file is left alone this long after its last change
}

// Error is a configuration mistake: the agent exits with status 2.
type Error struct{ msg string }

func (e *Error) Error() string { return e.msg }

func errorf(format string, args ...any) error { return &Error{fmt.Sprintf(format, args...)} }

// IsError reports whether err is a configuration error.
func IsError(err error) bool {
	var e *Error
	return errors.As(err, &e)
}

var address = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9.:-]{0,254}$`)

// FromEnv reads the settings through getenv (os.Getenv in production).
func FromEnv(getenv func(string) string) (Config, error) {
	get := func(name, fallback string) string {
		if value := strings.TrimSpace(getenv(name)); value != "" {
			return value
		}
		return fallback
	}
	r := reader{getenv: getenv}
	c := Config{
		BackendURL:       get("XGPU_BACKEND_URL", ""),
		ServerToken:      get("XGPU_SERVER_TOKEN", ""),
		Capabilities:     list(get("XGPU_CAPABILITIES", "blender-render")),
		Site:             get("XGPU_SITE", ""),
		Address:          get("XGPU_ADDRESS", ""),
		WorkDir:          get("XGPU_WORK_DIR", "/var/lib/xgpu-agent"),
		LogFlush:         r.seconds("XGPU_LOG_FLUSH_SECONDS", 1, 0.05),
		KeepWorkDirs:     boolean(getenv("XGPU_KEEP_WORK_DIRS"), false),
		Runner:           strings.ToLower(get("XGPU_RUNNER", "docker")),
		Docker:           get("XGPU_DOCKER_BIN", "docker"),
		GPUs:             get("XGPU_GPUS", "auto"),
		ContainerUser:    get("XGPU_CONTAINER_USER", "auto"),
		ContainerNetwork: get("XGPU_CONTAINER_NETWORK", "none"),
		SlotCPUs:         r.float("XGPU_SLOT_CPUS", 0, 0.1),
		SlotMemoryMB:     r.integer("XGPU_SLOT_MEMORY_MB", 0, 128),
		PidsLimit:        r.integer("XGPU_PIDS_LIMIT", 4096, 16),
		GangNetwork:      get("XGPU_GANG_NETWORK", "host"),
		GangShmSize:      get("XGPU_GANG_SHM_SIZE", "1g"),
		NCCLSocketIfname: get("XGPU_NCCL_SOCKET_IFNAME", ""),
		AllowInternet:    boolean(getenv("XGPU_ALLOW_INTERNET"), false),
		InternetNetwork:  get("XGPU_INTERNET_NETWORK", "bridge"),
		InternetUser:     get("XGPU_INTERNET_USER", "1001:1001"),
		Sync:             r.seconds("XGPU_SYNC_SECONDS", 60, 1),
		SyncSettle:       r.seconds("XGPU_SYNC_SETTLE_SECONDS", 5, 0),
	}
	if r.err != nil {
		return Config{}, r.err
	}
	if c.BackendURL == "" {
		return Config{}, errorf("XGPU_BACKEND_URL is required")
	}
	if c.ServerToken == "" {
		return Config{}, errorf("XGPU_SERVER_TOKEN is required (the token returned by POST /servers)")
	}
	if c.Runner != "docker" && c.Runner != "native" && c.Runner != "auto" {
		return Config{}, errorf("XGPU_RUNNER must be docker, native, or auto, got %q", c.Runner)
	}
	if c.Address != "" && !address.MatchString(c.Address) {
		return Config{}, errorf("XGPU_ADDRESS must be an IP address or a host name, got %q", c.Address)
	}
	labels, err := parseLabels(getenv("XGPU_LABELS"))
	if err != nil {
		return Config{}, err
	}
	c.Labels = labels
	nativeTools, err := parseLabels(getenv("XGPU_NATIVE_TOOLS"))
	if err != nil {
		return Config{}, errorf("XGPU_NATIVE_TOOLS: %v", err)
	}
	c.NativeTools = nativeTools
	extra, err := splitArgs(getenv("XGPU_DOCKER_EXTRA_ARGS"))
	if err != nil {
		return Config{}, err
	}
	c.DockerExtraArgs = extra
	return c, nil
}

// reader parses numbers and keeps the first error.
type reader struct {
	getenv func(string) string
	err    error
}

func (r *reader) float(name string, fallback, minimum float64) float64 {
	raw := strings.TrimSpace(r.getenv(name))
	if raw == "" {
		return fallback
	}
	value, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		r.fail(errorf("%s: %q is not a number", name, raw))
		return fallback
	}
	if value < minimum {
		r.fail(errorf("%s must be >= %g", name, minimum))
	}
	return value
}

func (r *reader) integer(name string, fallback, minimum int) int {
	raw := strings.TrimSpace(r.getenv(name))
	if raw == "" {
		return fallback
	}
	value, err := strconv.Atoi(raw)
	if err != nil {
		r.fail(errorf("%s: %q is not a number", name, raw))
		return fallback
	}
	if value < minimum {
		r.fail(errorf("%s must be >= %d", name, minimum))
	}
	return value
}

func (r *reader) seconds(name string, fallback, minimum float64) time.Duration {
	return time.Duration(r.float(name, fallback, minimum) * float64(time.Second))
}

func (r *reader) fail(err error) {
	if r.err == nil {
		r.err = err
	}
}

func list(value string) []string {
	var items []string
	for _, item := range strings.Split(value, ",") {
		if item = strings.TrimSpace(item); item != "" {
			items = append(items, item)
		}
	}
	return items
}

func boolean(value string, fallback bool) bool {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "" {
		return fallback
	}
	return value == "1" || value == "true" || value == "yes" || value == "on"
}

func parseLabels(value string) (map[string]string, error) {
	labels := map[string]string{}
	for _, item := range list(value) {
		key, val, ok := strings.Cut(item, "=")
		if !ok {
			return nil, errorf("XGPU_LABELS entry %q is not key=value", item)
		}
		labels[strings.TrimSpace(key)] = strings.TrimSpace(val)
	}
	return labels, nil
}

// splitArgs splits like a POSIX shell: whitespace separates, single and double quotes group,
// a backslash escapes the next character (outside single quotes).
func splitArgs(value string) ([]string, error) {
	var (
		args    []string
		current strings.Builder
		inWord  bool
		quote   rune
		escaped bool
	)
	for _, r := range value {
		switch {
		case escaped:
			current.WriteRune(r)
			escaped = false
		case quote == '\'':
			if r == '\'' {
				quote = 0
			} else {
				current.WriteRune(r)
			}
		case r == '\\':
			escaped, inWord = true, true
		case quote == '"':
			if r == '"' {
				quote = 0
			} else {
				current.WriteRune(r)
			}
		case r == '\'' || r == '"':
			quote, inWord = r, true
		case r == ' ' || r == '\t' || r == '\n':
			if inWord {
				args = append(args, current.String())
				current.Reset()
				inWord = false
			}
		default:
			current.WriteRune(r)
			inWord = true
		}
	}
	if quote != 0 || escaped {
		return nil, errorf("XGPU_DOCKER_EXTRA_ARGS: unterminated quote or escape")
	}
	if inWord {
		args = append(args, current.String())
	}
	return args, nil
}
