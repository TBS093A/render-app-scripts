package pyenv

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

var aiRuntime = Runtime{Version: "3.11", Torch: "2.5.1", Packages: []string{"transformers==4.46.3", "peft==0.13.2"}}

func TestCommandsBuildTheVenvThenInstallTorchAndPackagesInOneResolution(t *testing.T) {
	m := &Manager{TorchBackend: "cu124"}
	got := m.Commands(aiRuntime, "/envs/a")
	if len(got) != 2 || strings.Join(got[0], " ") != "venv --python 3.11 --no-config /envs/a" {
		t.Fatalf("commands %q", got)
	}
	install := strings.Join(got[1], " ")
	want := "pip install --no-config --python " + Interpreter("/envs/a") +
		" --torch-backend cu124 torch==2.5.1 transformers==4.46.3 peft==0.13.2"
	if install != want {
		t.Fatalf("install\n got %s\nwant %s", install, want)
	}
	if bare := m.Commands(Runtime{Version: "3.12"}, "/envs/b"); len(bare) != 1 {
		t.Fatalf("a runtime without packages only needs the venv: %q", bare)
	}
}

func TestEqualRuntimesShareAVenvAndTheTorchBackendSeparatesThem(t *testing.T) {
	gpu, cpu := &Manager{TorchBackend: "cu124"}, &Manager{TorchBackend: "cpu"}
	if gpu.Key(aiRuntime) != gpu.Key(aiRuntime) || gpu.Key(aiRuntime) == cpu.Key(aiRuntime) {
		t.Fatal("the key must be stable per runtime and differ per torch backend")
	}
	other := aiRuntime
	other.Version = "3.12"
	if gpu.Key(other) == gpu.Key(aiRuntime) || !strings.HasPrefix(gpu.Key(other), "py3.12-") {
		t.Fatalf("keys %s %s", gpu.Key(other), gpu.Key(aiRuntime))
	}
}

// fakeUV writes a uv that records its arguments and, for "venv", creates the interpreter.
func fakeUV(t *testing.T) (path, calls string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script fake")
	}
	dir := t.TempDir()
	calls = filepath.Join(dir, "calls")
	path = filepath.Join(dir, "uv")
	script := "#!/bin/sh\necho \"$@\" >> " + calls + "\n" +
		"if [ \"$1\" = venv ]; then mkdir -p \"$5/bin\"; printf '#!/bin/sh\\necho python \"$@\"\\n' > \"$5/bin/python\"; chmod +x \"$5/bin/python\"; fi\n" +
		"echo \"uv $1 done\"\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path, calls
}

func managerWith(t *testing.T, uv string) *Manager {
	return &Manager{
		Root:         t.TempDir(),
		TorchBackend: "cpu",
		Environ:      []string{"PATH=" + os.Getenv("PATH")},
		UV:           func(context.Context, io.Writer) (string, error) { return uv, nil },
	}
}

func TestEnsureBuildsOnceAndReusesTheReadyVenv(t *testing.T) {
	uv, calls := fakeUV(t)
	m := managerWith(t, uv)
	var log bytes.Buffer
	python, err := m.Ensure(context.Background(), aiRuntime, &log)
	if err != nil {
		t.Fatal(err, log.String())
	}
	if python != Interpreter(filepath.Join(m.Root, "envs", m.Key(aiRuntime))) {
		t.Fatalf("python %s", python)
	}
	if !strings.Contains(log.String(), "building python 3.11 environment") || !strings.Contains(log.String(), "uv pip done") {
		t.Fatalf("the build is in the attempt log: %s", log.String())
	}
	again, err := m.Ensure(context.Background(), aiRuntime, io.Discard)
	if err != nil || again != python {
		t.Fatalf("reuse: %s %v", again, err)
	}
	recorded, _ := os.ReadFile(calls)
	if n := strings.Count(string(recorded), "\n"); n != 2 {
		t.Fatalf("uv ran %d times, want 2 (venv + install once):\n%s", n, recorded)
	}
}

func TestEnsureRebuildsAVenvWhoseBuildDidNotFinish(t *testing.T) {
	uv, calls := fakeUV(t)
	m := managerWith(t, uv)
	broken := filepath.Join(m.Root, "envs", m.Key(aiRuntime))
	if err := os.MkdirAll(broken, 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(broken, "half-installed"), nil, 0o640); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Ensure(context.Background(), aiRuntime, io.Discard); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(broken, "half-installed")); !os.IsNotExist(err) {
		t.Fatal("the unfinished venv must be removed first")
	}
	if recorded, _ := os.ReadFile(calls); !strings.HasPrefix(string(recorded), "venv --python 3.11") {
		t.Fatalf("calls %s", recorded)
	}
}

func TestEnsureReportsAFailedInstallAndLeavesNoReadyVenv(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell script fake")
	}
	dir := t.TempDir()
	uv := filepath.Join(dir, "uv")
	script := "#!/bin/sh\nif [ \"$1\" = venv ]; then mkdir -p \"$5/bin\"; exit 0; fi\necho 'no matching distribution'\nexit 2\n"
	if err := os.WriteFile(uv, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	m := managerWith(t, uv)
	var log bytes.Buffer
	if _, err := m.Ensure(context.Background(), aiRuntime, &log); err == nil || !strings.Contains(err.Error(), "uv pip") {
		t.Fatalf("err %v", err)
	}
	if !strings.Contains(log.String(), "no matching distribution") {
		t.Fatalf("uv's output belongs in the log: %s", log.String())
	}
	if _, err := os.Stat(filepath.Join(m.Root, "envs", m.Key(aiRuntime), readyMarker)); !os.IsNotExist(err) {
		t.Fatal("a failed build must not be marked ready")
	}
}

func tarGz(t *testing.T, name string, content []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	_ = tw.WriteHeader(&tar.Header{Name: "uv-dir/", Typeflag: tar.TypeDir, Mode: 0o755})
	_ = tw.WriteHeader(&tar.Header{Name: "uv-dir/" + name, Typeflag: tar.TypeReg, Mode: 0o755, Size: int64(len(content))})
	_, _ = tw.Write(content)
	_ = tw.Close()
	_ = gz.Close()
	return buf.Bytes()
}

func TestPinnedUVIsDownloadedVerifiedAndKept(t *testing.T) {
	platform := runtime.GOOS + "/" + runtime.GOARCH
	if runtime.GOOS == "windows" {
		t.Skip("tar.gz fixture")
	}
	archive := tarGz(t, uvExe(), []byte("uv binary"))
	sum := sha256.Sum256(archive)
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests++
		_, _ = w.Write(archive)
	}))
	defer server.Close()
	oldBase := UVDownloadBase
	oldArchive, had := uvArchives[platform]
	defer func() {
		UVDownloadBase = oldBase
		if had {
			uvArchives[platform] = oldArchive
		} else {
			delete(uvArchives, platform)
		}
	}()
	UVDownloadBase = server.URL + "/"
	uvArchives[platform] = uvArchive{"uv.tar.gz", hex.EncodeToString(sum[:])}

	root := t.TempDir()
	path, err := PinnedUV(context.Background(), root, server.Client(), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(path); string(data) != "uv binary" || path != filepath.Join(root, "uv", UVVersion, uvExe()) {
		t.Fatalf("uv at %s: %q", path, data)
	}
	if _, err := PinnedUV(context.Background(), root, server.Client(), io.Discard); err != nil || requests != 1 {
		t.Fatalf("the downloaded uv is reused: requests=%d err=%v", requests, err)
	}

	uvArchives[platform] = uvArchive{"uv.tar.gz", strings.Repeat("0", 64)}
	if _, err := PinnedUV(context.Background(), t.TempDir(), server.Client(), io.Discard); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("a changed archive must be refused, got %v", err)
	}
}
