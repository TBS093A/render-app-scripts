package pyenv

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// UVVersion is the uv the agent downloads when the host has none; its archives are pinned by
// SHA-256 (from the release's .sha256 files), so a changed download is refused.
const UVVersion = "0.13.14"

type uvArchive struct {
	name   string
	sha256 string
}

var uvArchives = map[string]uvArchive{
	"linux/amd64":   {"uv-x86_64-unknown-linux-gnu.tar.gz", "7102a7a85acbd33cd847451ead0b1e955ce28029e17ddb6bcc2bbc35f8fa2595"},
	"linux/arm64":   {"uv-aarch64-unknown-linux-gnu.tar.gz", "491d65a789c851fd4c05d7bcd053086bcfd0c949f4bacf80dff267da2d2b16bc"},
	"windows/amd64": {"uv-x86_64-pc-windows-msvc.zip", "6590eab7ee7abf178b34ac8213e3b9ecff61c79c04a4f84cc381481cd0269113"},
}

// UVDownloadBase is where the pinned archives come from (a variable for tests).
var UVDownloadBase = "https://github.com/astral-sh/uv/releases/download/" + UVVersion + "/"

func uvExe() string {
	if runtime.GOOS == "windows" {
		return "uv.exe"
	}
	return "uv"
}

// PinnedUV returns the uv under root/uv/<version>, downloading and verifying it the first time.
func PinnedUV(ctx context.Context, root string, client *http.Client, out io.Writer) (string, error) {
	target := filepath.Join(root, "uv", UVVersion, uvExe())
	if _, err := os.Stat(target); err == nil {
		return target, nil
	}
	archive, ok := uvArchives[runtime.GOOS+"/"+runtime.GOARCH]
	if !ok {
		return "", fmt.Errorf("no pinned uv for %s/%s: install uv and set it in XGPU_NATIVE_TOOLS (uv=...)", runtime.GOOS, runtime.GOARCH)
	}
	fmt.Fprintf(out, "xgpu-agent: downloading uv %s\n", UVVersion)
	data, err := download(ctx, client, UVDownloadBase+archive.name)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != archive.sha256 {
		return "", fmt.Errorf("uv %s: checksum %s, want %s", archive.name, got, archive.sha256)
	}
	binary, err := extract(archive.name, data, uvExe())
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o750); err != nil {
		return "", err
	}
	tmp := target + ".tmp"
	if err := os.WriteFile(tmp, binary, 0o750); err != nil {
		return "", err
	}
	return target, os.Rename(tmp, target)
}

func download(ctx context.Context, client *http.Client, url string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, 256<<20))
}

// extract returns the file named exe (at any depth) from a .zip or .tar.gz archive.
func extract(name string, data []byte, exe string) ([]byte, error) {
	if strings.HasSuffix(name, ".zip") {
		zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			return nil, err
		}
		for _, f := range zr.File {
			if filepath.Base(f.Name) == exe {
				rc, err := f.Open()
				if err != nil {
					return nil, err
				}
				defer rc.Close()
				return io.ReadAll(rc)
			}
		}
		return nil, fmt.Errorf("%s has no %s", name, exe)
	}
	gz, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil, fmt.Errorf("%s has no %s", name, exe)
		}
		if err != nil {
			return nil, err
		}
		if hdr.Typeflag == tar.TypeReg && filepath.Base(hdr.Name) == exe {
			return io.ReadAll(tr)
		}
	}
}
