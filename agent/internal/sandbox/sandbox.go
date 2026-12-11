// Package sandbox decides what an attempt container may do, and is the one place that turns it
// into "docker run". Spec is per attempt (what to run, whether it needs a GPU, how many slots
// share the host); Policy is per node (sandbox and host size), built once at startup by
// BuildPolicy. Resources follow from both, so a change of tasks_limit in the backend resizes the
// next containers without restarting the agent.
package sandbox

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/TBS093A/xgpu-agent/agent/internal/config"
	"github.com/TBS093A/xgpu-agent/agent/internal/pyenv"
)

const (
	AgentLabel = "xgpu.agent"
	auto       = "auto"
)

// User is a container uid:gid.
type User struct{ UID, GID int }

func (u User) String() string { return fmt.Sprintf("%d:%d", u.UID, u.GID) }

// DefaultUser is the image user of images/blender (and a safe default for others) when the
// agent itself runs as root.
var DefaultUser = User{10001, 10001}

// ErrNoGPU: the attempt needs a GPU on a node without GPU access.
var ErrNoGPU = errors.New("the task needs a GPU, but this node has no GPU access (see XGPU_GPUS)")

// Mount is a host directory mounted read-write into the container.
type Mount struct{ Host, Container string }

type Spec struct {
	Name    string
	Image   string
	Command []string
	Env     map[string]string
	// SecretEnv are resolved project secrets. Their values never go on a command line (visible in
	// ps and logged at start): docker gets only the names (-e NAME) and reads the values from
	// its own environment (SecretEnviron).
	SecretEnv map[string]string
	Mounts    []Mount
	GPU       bool     // the task needs a GPU (assignment requirements)
	GPUUUIDs  []string // exact GPU UUIDs leased by the scheduler (R02)
	CPUCores  float64  // explicit CPU core reservation (0 = slot share)
	RAMMB     int      // explicit RAM reservation in MiB (0 = slot share)
	Slots     int      // attempt containers sharing the host (the server's tasks_limit)
	// overrides of the policy
	Network  string // a multi-node gang: the host network; an internet attempt: a bridge
	ShmSize  string // /dev/shm size (NCCL between the GPUs of a gang rank)
	ReadOnly *bool  // an internet attempt: a writable root
	User     *User  // an internet attempt: its image's user
	// Python: the environment a native runner builds for a command starting with python.
	Python *pyenv.Runtime
}

type Resources struct {
	CPUs     float64
	MemoryMB int // swap included
	GPUs     string
}

// Policy is the sandbox of every attempt container. Inputs and outputs are moved by the agent,
// so the container needs no network; it writes only to its mounts and to a tmpfs /tmp.
type Policy struct {
	HostCPUs     int
	HostMemoryMB int
	User         *User
	GPUs         string // the node's GPU access as a --gpus value; "": no GPUs
	SlotCPUs     float64
	SlotMemoryMB int
	PidsLimit    int
	Network      string
	ReadOnly     bool
	Tmpfs        []string
	ExtraArgs    []string
}

func (p Policy) Resources(slots int, gpu bool) (Resources, error) {
	if gpu && p.GPUs == "" {
		return Resources{}, ErrNoGPU
	}
	cpus, memory := SlotLimits(p.HostCPUs, p.HostMemoryMB, slots)
	r := Resources{CPUs: cpus, MemoryMB: memory}
	if p.SlotCPUs > 0 {
		r.CPUs = p.SlotCPUs
	}
	if p.SlotMemoryMB > 0 {
		r.MemoryMB = p.SlotMemoryMB
	}
	if gpu {
		r.GPUs = p.GPUs
	}
	return r, nil
}

// ResolveSpecResources applies explicit scheduler allocations (R01/R02) on top of node policy:
// assigned GPU UUIDs are passed exclusively via --gpus device=<uuid1>,<uuid2> (never "all").
func (p Policy) ResolveSpecResources(spec Spec) (Resources, error) {
	needsGPU := spec.GPU || len(spec.GPUUUIDs) > 0
	r, err := p.Resources(spec.Slots, needsGPU)
	if err != nil {
		return Resources{}, err
	}
	if spec.CPUCores > 0 {
		cpus := spec.CPUCores
		if p.HostCPUs > 0 && cpus > float64(p.HostCPUs) {
			cpus = float64(p.HostCPUs)
		}
		r.CPUs = math.Round(cpus*100) / 100
	}
	if spec.RAMMB > 0 {
		mem := spec.RAMMB
		if p.HostMemoryMB > 0 && mem > p.HostMemoryMB {
			mem = p.HostMemoryMB
		}
		r.MemoryMB = max(512, mem)
	}
	if len(spec.GPUUUIDs) > 0 {
		clean := make([]string, 0, len(spec.GPUUUIDs))
		for _, id := range spec.GPUUUIDs {
			trimmed := strings.TrimSpace(id)
			if trimmed == "" || strings.ContainsAny(trimmed, " \t\n\r,\"'") {
				return Resources{}, fmt.Errorf("invalid GPU device identifier %q", id)
			}
			clean = append(clean, trimmed)
		}
		r.GPUs = "device=" + strings.Join(clean, ",")
	}
	return r, nil
}

// HostFacts are what the policy is derived from.
type HostFacts struct {
	CPUs     int
	MemoryMB int
	GPUCount int
	EUID     int
	EGID     int
}

// SlotLimits splits the host between slots containers, keeping a reserve for the OS, docker and
// the agent (1 CPU on hosts with more than 2, 1 GiB on hosts with more than 4).
func SlotLimits(hostCPUs, hostMemoryMB, slots int) (float64, int) {
	slots = max(1, slots)
	reserveCPUs := 0.0
	if hostCPUs > 2 {
		reserveCPUs = 1
	}
	reserveMemory := 0
	if hostMemoryMB > 4*1024 {
		reserveMemory = 1024
	}
	cpus := max(1.0, (float64(hostCPUs)-reserveCPUs)/float64(slots))
	memory := max(512, (hostMemoryMB-reserveMemory)/slots)
	return math.Round(cpus*100) / 100, memory
}

// ResolveGPUs: "auto" means all GPUs when the host has any, none otherwise (plain runc hosts
// reject --gpus).
func ResolveGPUs(setting string, gpuCount int) string {
	value := strings.ToLower(strings.TrimSpace(setting))
	switch value {
	case auto:
		if gpuCount > 0 {
			return "all"
		}
		return ""
	case "", "none", "0", "false", "off":
		return ""
	}
	return strings.TrimSpace(setting)
}

func ParseUser(value string) (User, error) {
	uidText, gidText, _ := strings.Cut(value, ":")
	uid, err := strconv.Atoi(strings.TrimSpace(uidText))
	if err != nil {
		return User{}, policyError("container user must be uid[:gid], got %q", value)
	}
	gid := uid
	if gidText != "" {
		if gid, err = strconv.Atoi(strings.TrimSpace(gidText)); err != nil {
			return User{}, policyError("container user must be uid[:gid], got %q", value)
		}
	}
	return User{uid, gid}, nil
}

// ResolveUser: "auto" is the agent's own user, so attempt files stay its own; as root, the
// unprivileged image user. A non-root agent cannot hand its directories to another user, so it
// may only run containers as itself.
func ResolveUser(setting string, euid, egid int) (User, error) {
	if strings.ToLower(strings.TrimSpace(setting)) == auto {
		if euid != 0 {
			return User{euid, egid}, nil
		}
		return DefaultUser, nil
	}
	user, err := ParseUser(setting)
	if err != nil {
		return User{}, err
	}
	if user.UID == 0 {
		return User{}, policyError("containers must not run as root")
	}
	if euid != 0 && user != (User{euid, egid}) {
		return User{}, policyError("a non-root agent (%d:%d) can only run containers as itself, not %s", euid, egid, user)
	}
	return user, nil
}

// PolicyError is a sandbox setting the agent refuses to start with (it exits with status 2).
type PolicyError struct{ msg string }

func (e *PolicyError) Error() string { return e.msg }

func policyError(format string, args ...any) error {
	return &PolicyError{fmt.Sprintf(format, args...)}
}

func BuildPolicy(c config.Config, host HostFacts) (Policy, error) {
	user, err := ResolveUser(c.ContainerUser, host.EUID, host.EGID)
	if err != nil {
		return Policy{}, err
	}
	return Policy{
		HostCPUs:     host.CPUs,
		HostMemoryMB: host.MemoryMB,
		User:         &user,
		GPUs:         ResolveGPUs(c.GPUs, host.GPUCount),
		SlotCPUs:     c.SlotCPUs,
		SlotMemoryMB: c.SlotMemoryMB,
		PidsLimit:    c.PidsLimit,
		Network:      c.ContainerNetwork,
		ReadOnly:     true,
		Tmpfs:        []string{"/tmp"},
		ExtraArgs:    c.DockerExtraArgs,
	}, nil
}

// RunArgs is the docker command line of the attempt (without the docker binary).
func RunArgs(spec Spec, p Policy) ([]string, error) {
	r, err := p.ResolveSpecResources(spec)
	if err != nil {
		return nil, err
	}
	args := []string{"run", "--rm", "--name", spec.Name, "--label", AgentLabel + "=1"}
	// sandbox
	network := p.Network
	if spec.Network != "" {
		network = spec.Network
	}
	args = append(args, "--network", network, "--cap-drop", "ALL", "--security-opt", "no-new-privileges")
	user := p.User
	if spec.User != nil {
		user = spec.User
	}
	if user != nil {
		args = append(args, "--user", user.String())
	}
	readOnly := p.ReadOnly
	if spec.ReadOnly != nil {
		readOnly = *spec.ReadOnly
	}
	if readOnly {
		args = append(args, "--read-only")
	}
	for _, path := range p.Tmpfs {
		args = append(args, "--tmpfs", path)
	}
	// resources
	args = append(args, "--cpus", strconv.FormatFloat(r.CPUs, 'g', -1, 64))
	memory := fmt.Sprintf("%dm", r.MemoryMB)
	args = append(args, "--memory", memory, "--memory-swap", memory)
	if spec.ShmSize != "" {
		args = append(args, "--shm-size", spec.ShmSize)
	}
	if p.PidsLimit > 0 {
		args = append(args, "--pids-limit", strconv.Itoa(p.PidsLimit))
	}
	if r.GPUs != "" {
		args = append(args, "--gpus", r.GPUs)
	}
	// attempt
	for _, m := range spec.Mounts {
		args = append(args, "-v", m.Host+":"+m.Container+":rw")
	}
	for _, key := range sortedKeys(spec.Env) {
		if _, secret := spec.SecretEnv[key]; !secret {
			args = append(args, "-e", key+"="+spec.Env[key])
		}
	}
	for _, key := range sortedKeys(spec.SecretEnv) {
		args = append(args, "-e", key) // the value comes from docker's environment
	}
	args = append(args, p.ExtraArgs...)
	args = append(args, spec.Image)
	return append(args, spec.Command...), nil
}

// AllEnv is the whole environment of the attempt, secrets included (a secret wins a name clash),
// for a runner that sets the process environment itself rather than through a command line.
func (s Spec) AllEnv() map[string]string {
	all := make(map[string]string, len(s.Env)+len(s.SecretEnv))
	for key, value := range s.Env {
		all[key] = value
	}
	for key, value := range s.SecretEnv {
		all[key] = value
	}
	return all
}

// SecretEnviron is the secrets as NAME=value pairs for the environment of the process that
// starts the container.
func SecretEnviron(spec Spec) []string {
	pairs := make([]string, 0, len(spec.SecretEnv))
	for _, key := range sortedKeys(spec.SecretEnv) {
		pairs = append(pairs, key+"="+spec.SecretEnv[key])
	}
	return pairs
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}
