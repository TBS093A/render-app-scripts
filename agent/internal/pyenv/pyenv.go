// Package pyenv builds the Python environments AI attempts run in on a native node (no Docker).
//
// A Docker node runs AI scripts in the inference image. A native node has no image, so the
// assignment names what the image would have brought (protocol.PythonRuntime: the Python version,
// torch and the packages) and the agent builds it with uv: uv installs a standalone CPython of
// that version (never the host's python, nor the Windows Store alias), creates a venv and
// installs torch (CUDA wheels when the host has an NVIDIA GPU) and the packages. Each distinct
// runtime gets its own venv under Root, kept between attempts and reused once complete.
package pyenv

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"time"
)

// Runtime is the environment an attempt needs (the assignment's "python").
type Runtime struct {
	Version  string   `json:"version"`
	Torch    string   `json:"torch,omitempty"`
	Packages []string `json:"packages,omitempty"`
}

const readyMarker = ".xgpu-ready"

// Manager owns the environments under Root (<work dir>/python).
type Manager struct {
	Root string
	// TorchBackend is uv's --torch-backend: "cu124" on a host with an NVIDIA GPU, else "cpu".
	TorchBackend string
	// Environ is the environment of the uv processes (the host's allowlisted variables).
	Environ []string
	// UV resolves the uv executable (the operator's, or the pinned one downloaded on first use).
	UV func(ctx context.Context, out io.Writer) (string, error)

	mu    sync.Mutex
	locks map[string]*sync.Mutex
}

// TorchBackendFor is the --torch-backend of a host: cu124 (torch 2.5 wheels, still with Maxwell
// sm_50 kernels) when an NVIDIA GPU is usable, cpu otherwise.
func TorchBackendFor(nvidia bool) string {
	if nvidia {
		return "cu124"
	}
	return "cpu"
}

// Key names the venv of a runtime on this host: equal runtimes share one.
func (m *Manager) Key(rt Runtime) string {
	raw, _ := json.Marshal(struct {
		Runtime
		Backend string
	}{rt, m.TorchBackend})
	sum := sha256.Sum256(raw)
	return "py" + rt.Version + "-" + hex.EncodeToString(sum[:])[:12]
}

// Interpreter is the venv's python executable.
func Interpreter(venv string) string {
	if runtime.GOOS == "windows" {
		return filepath.Join(venv, "Scripts", "python.exe")
	}
	return filepath.Join(venv, "bin", "python")
}

// Commands are the uv invocations that build the venv of rt at venv (argv without uv itself).
func (m *Manager) Commands(rt Runtime, venv string) [][]string {
	commands := [][]string{{"venv", "--python", rt.Version, "--no-config", venv}}
	if rt.Torch == "" && len(rt.Packages) == 0 {
		return commands
	}
	// one resolution, so the packages that need torch keep the torch of the chosen backend
	install := []string{"pip", "install", "--no-config", "--python", Interpreter(venv)}
	if rt.Torch != "" {
		install = append(install, "--torch-backend", m.TorchBackend, "torch=="+rt.Torch)
	}
	return append(commands, append(install, rt.Packages...))
}

// uvEnviron is Environ plus where uv keeps its CPython builds and download cache, and the
// rule that it uses only those builds (never a host python).
func (m *Manager) uvEnviron() []string {
	return append(append([]string{}, m.Environ...),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(m.Root, "interpreters"),
		"UV_CACHE_DIR="+filepath.Join(m.Root, "cache"),
		"UV_PYTHON_PREFERENCE=only-managed",
		"UV_NO_PROGRESS=1",
	)
}

func (m *Manager) lock(key string) *sync.Mutex {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.locks == nil {
		m.locks = map[string]*sync.Mutex{}
	}
	if m.locks[key] == nil {
		m.locks[key] = &sync.Mutex{}
	}
	return m.locks[key]
}

// Ensure returns the interpreter of rt's venv, building it first if needed (its output goes to
// out, i.e. the attempt log). Attempts needing the same runtime wait for one build.
func (m *Manager) Ensure(ctx context.Context, rt Runtime, out io.Writer) (string, error) {
	if rt.Version == "" {
		return "", fmt.Errorf("python runtime without a version")
	}
	key := m.Key(rt)
	venv := filepath.Join(m.Root, "envs", key)
	l := m.lock(key)
	l.Lock()
	defer l.Unlock()
	if _, err := os.Stat(filepath.Join(venv, readyMarker)); err == nil {
		fmt.Fprintf(out, "xgpu-agent: python %s environment %s is ready\n", rt.Version, key)
		return Interpreter(venv), nil
	}
	if err := os.RemoveAll(venv); err != nil { // a build that did not finish
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(venv), 0o750); err != nil {
		return "", err
	}
	uv, err := m.UV(ctx, out)
	if err != nil {
		return "", err
	}
	fmt.Fprintf(out, "xgpu-agent: building python %s environment %s (torch %s, %s); the first time takes a while\n",
		rt.Version, key, rt.Torch, m.TorchBackend)
	for _, args := range m.Commands(rt, venv) {
		cmd := exec.CommandContext(ctx, uv, args...)
		cmd.Env = m.uvEnviron()
		cmd.Stdout, cmd.Stderr = out, out
		// once a stop kills uv, do not wait for children that still hold its output open
		cmd.WaitDelay = 2 * time.Second
		if err := cmd.Run(); err != nil {
			return "", fmt.Errorf("uv %s: %w", args[0], err)
		}
	}
	marker, _ := json.Marshal(rt)
	if err := os.WriteFile(filepath.Join(venv, readyMarker), marker, 0o640); err != nil {
		return "", err
	}
	return Interpreter(venv), nil
}
