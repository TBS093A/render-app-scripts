package runner

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/TBS093A/xgpu-agent/agent/internal/pyenv"
)

// toolProxyVars reach the uv processes besides the native allowlist: package and CPython
// downloads go through the host's proxy and certificates.
var toolProxyVars = []string{"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
	"SSL_CERT_FILE", "SSL_CERT_DIR"}

// EnablePython lets the native runner build the Python environment of AI attempts (uv venvs
// under <workDir>/python) instead of running whatever python the host has. uv is the one in
// XGPU_NATIVE_TOOLS or PATH, else a pinned build downloaded on first use.
func (n *Native) EnablePython(workDir string) {
	root := filepath.Join(workDir, "python")
	env := filterHostEnv(os.Environ())
	for _, name := range toolProxyVars {
		if value, ok := os.LookupEnv(name); ok {
			env = append(env, name+"="+value)
		}
	}
	n.Python = &pyenv.Manager{
		Root:         root,
		TorchBackend: pyenv.TorchBackendFor(n.hasNVIDIA()),
		Environ:      env,
		UV: func(ctx context.Context, out io.Writer) (string, error) {
			if uv, err := n.resolveExecutable("uv", nil); err == nil {
				return uv, nil
			}
			return pyenv.PinnedUV(ctx, root, &http.Client{Timeout: 10 * time.Minute}, out)
		},
	}
}

// hasNVIDIA: the node may use GPUs and nvidia-smi is there (it comes with the driver).
func (n *Native) hasNVIDIA() bool {
	if n.Policy.GPUs == "" || n.Policy.GPUs == "none" {
		return false
	}
	_, err := n.resolveExecutable("nvidia-smi", nil)
	return err == nil
}
