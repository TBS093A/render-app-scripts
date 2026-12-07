//go:build e2e

// Package e2e runs the xgpu-agent binary against a real backend, end to end, with nothing faked:
// PostgreSQL, MinIO and the backend image in docker (started by .github/workflows/agent-e2e.yml),
// the agent with the real docker runner, and the Blender, ffmpeg and gltf-preview images, all on
// the CPU. The test plays the user: it uploads models, submits jobs and checks what lands in
// storage through the backend's presigned links.
//
//	go test -tags e2e -v -timeout 30m ./e2e
//
// Settings (environment): XGPU_E2E_BACKEND (backend URL), XGPU_E2E_AGENT (agent binary),
// XGPU_E2E_SCENE (.blend with frames 1-4), XGPU_E2E_GLTF (.gltf model), XGPU_E2E_FFMPEG_IMAGE.
package e2e

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
)

var pngSignature = []byte("\x89PNG\r\n\x1a\n")

func setting(t *testing.T, name string) string {
	t.Helper()
	value := os.Getenv(name)
	if value == "" {
		t.Fatalf("%s is not set (the e2e test runs from .github/workflows/agent-e2e.yml)", name)
	}
	return value
}

// api is the user-facing side of the backend.
type api struct {
	t     *testing.T
	base  string
	token string
}

func (a *api) do(method, path string, body any, want int) map[string]any {
	a.t.Helper()
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			a.t.Fatal(err)
		}
		reader = bytes.NewReader(data)
	}
	req, err := http.NewRequest(method, a.base+path, reader)
	if err != nil {
		a.t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if a.token != "" {
		req.Header.Set("Authorization", "Bearer "+a.token)
	}
	return a.send(req, want)
}

func (a *api) send(req *http.Request, want int) map[string]any {
	a.t.Helper()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		a.t.Fatalf("%s %s: %v", req.Method, req.URL.Path, err)
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != want {
		a.t.Fatalf("%s %s: HTTP %d, want %d: %s", req.Method, req.URL.Path, resp.StatusCode, want, data)
	}
	out := map[string]any{}
	if len(data) > 0 {
		if err := json.Unmarshal(data, &out); err != nil {
			a.t.Fatalf("%s %s: %v: %s", req.Method, req.URL.Path, err, data)
		}
	}
	return out
}

// login registers a fresh user and keeps its token.
func (a *api) login() {
	suffix := make([]byte, 5)
	_, _ = rand.Read(suffix)
	name := "e2e" + hex.EncodeToString(suffix)
	a.do("POST", "/register", map[string]any{"login": name, "email": name + "@example.com", "password": "secret-pw-1"}, 200)
	form := url.Values{"username": {name}, "password": {"secret-pw-1"}}
	req, _ := http.NewRequest("POST", a.base+"/token", strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	a.token = a.send(req, 200)["access_token"].(string)
}

// model creates a catalog model and uploads the file the way a client does: PUT to upload_url.
func (a *api) model(name, extension, file string) map[string]any {
	data, err := os.ReadFile(file)
	if err != nil {
		a.t.Fatal(err)
	}
	model := a.do("POST", "/3d/models", map[string]any{"name": name, "extension": extension, "size": "1"}, 200)
	req, _ := http.NewRequest("PUT", model["upload_url"].(string), bytes.NewReader(data))
	req.ContentLength = int64(len(data))
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != 200 {
		a.t.Fatalf("upload of %s: %v %v", name, err, resp)
	}
	resp.Body.Close()
	return model
}

func (a *api) submit(workload string, params map[string]any) map[string]any {
	return a.do("POST", "/jobs", map[string]any{"workload_type": workload, "params": params}, 201)
}

func (a *api) job(id string) map[string]any { return a.do("GET", "/jobs/"+id, nil, 200) }

// wait polls the job until it ends; the agent log goes into the failure message.
func (a *api) wait(job map[string]any, agentLog string) map[string]any {
	a.t.Helper()
	id := job["id"].(string)
	deadline := time.Now().Add(10 * time.Minute)
	for time.Now().Before(deadline) {
		current := a.job(id)
		switch current["status"] {
		case "SUCCEEDED", "FAILED", "CANCELLED":
			return current
		}
		time.Sleep(2 * time.Second)
	}
	a.t.Fatalf("%s job %s did not finish: %v\n--- agent ---\n%s", job["workload_type"], id, a.job(id), tail(agentLog))
	return nil
}

// outputs lists the job's files: name -> presigned download link.
func (a *api) outputs(id string) map[string]string {
	page := a.do("GET", "/jobs/"+id+"/outputs?limit=100", nil, 200)
	files := map[string]string{}
	for _, item := range page["items"].([]any) {
		file := item.(map[string]any)
		files[file["name"].(string)] = file["url"].(string)
	}
	return files
}

// head downloads the first bytes of a file through its presigned link.
func head(t *testing.T, link string, n int) []byte {
	t.Helper()
	resp, err := http.Get(link)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("GET %s: HTTP %d", link, resp.StatusCode)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(resp.Body, buf); err != nil {
		t.Fatalf("GET %s: %v", link, err)
	}
	return buf
}

func tail(path string) string {
	data, _ := os.ReadFile(path)
	if len(data) > 6000 {
		data = data[len(data)-6000:]
	}
	return string(data)
}

func keys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

func TestRealJobsOnTheCPU(t *testing.T) {
	backend := setting(t, "XGPU_E2E_BACKEND")
	agentBin := setting(t, "XGPU_E2E_AGENT")
	scene := setting(t, "XGPU_E2E_SCENE")
	gltf := setting(t, "XGPU_E2E_GLTF")
	ffmpegImage := setting(t, "XGPU_E2E_FFMPEG_IMAGE")

	user := &api{t: t, base: backend}
	user.login()
	blend := user.model("e2e-cube", "blend", scene)
	preview := user.model("e2e-fixture", "gltf", gltf)
	server := user.do("POST", "/servers", map[string]any{
		"name": "e2e-node", "type": "RENDER", "description": "e2e", "is_shared": false, "tasks_limit": 2,
	}, 200)

	render := user.submit("blender-render", map[string]any{
		"model_id": blend["id"], "name": "e2e-cube", "frame_start": 1, "frame_end": 4, "frames_per_task": 2,
		"device": "CPU", "engine": "CYCLES", "samples": 4, "resolution_x": 64, "resolution_y": 64,
	})
	gltfJob := user.submit("gltf-preview", map[string]any{
		"model_id": preview["id"], "views": 3, "resolution_x": 160, "resolution_y": 120, "background": "transparent",
	})

	// The agent, as on a node: the real docker runner, no GPU on the runner.
	dir := t.TempDir()
	agentLog := filepath.Join(dir, "agent.log")
	logFile, err := os.Create(agentLog)
	if err != nil {
		t.Fatal(err)
	}
	agent := exec.Command(agentBin)
	agent.Env = append(os.Environ(),
		"XGPU_BACKEND_URL="+backend,
		"XGPU_SERVER_TOKEN="+server["token"].(string),
		"XGPU_CAPABILITIES=blender-render,video-encode,gltf-preview",
		"XGPU_SITE=e2e",
		"XGPU_WORK_DIR="+filepath.Join(dir, "work"),
		"XGPU_LOG_FLUSH_SECONDS=0.5",
	)
	agent.Stdout, agent.Stderr = logFile, logFile
	if err := agent.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- agent.Wait() }()
	stopped := false
	stop := func() error {
		if stopped {
			return nil
		}
		stopped = true
		_ = agent.Process.Signal(syscall.SIGTERM)
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		select {
		case err := <-exited:
			return err
		case <-ctx.Done():
			_ = agent.Process.Kill()
			return fmt.Errorf("the agent did not stop within a minute of SIGTERM")
		}
	}
	t.Cleanup(func() { _ = stop() })

	// Blender: two chunks of two frames, then the video of the render.
	done := user.wait(render, agentLog)
	if done["status"] != "SUCCEEDED" {
		t.Fatalf("render: %v\n--- agent ---\n%s", done, tail(agentLog))
	}
	if done["progress"] != 1.0 {
		t.Errorf("render progress %v, want 1", done["progress"])
	}
	result := done["result"].(map[string]any)
	renderID := result["render_id"]
	video := user.wait(user.submit("video-encode", map[string]any{
		"render_id": renderID, "device": "CPU", "fps": 12, "quality": 28,
	}), agentLog)
	if video["status"] != "SUCCEEDED" {
		t.Fatalf("video: %v\n--- agent ---\n%s", video, tail(agentLog))
	}
	previews := user.wait(gltfJob, agentLog)
	if previews["status"] != "SUCCEEDED" {
		t.Fatalf("gltf-preview: %v\n--- agent ---\n%s", previews, tail(agentLog))
	}
	if err := stop(); err != nil {
		t.Errorf("agent exit: %v\n%s", err, tail(agentLog))
	}

	// Frames and the video, in MinIO under the render's prefix.
	files := user.outputs(render["id"].(string))
	frames := []string{"frame_0001.png", "frame_0002.png", "frame_0003.png", "frame_0004.png"}
	if want := append(slices.Clone(frames), "video/video.mp4"); !slices.Equal(keys(files), want) {
		t.Fatalf("render outputs %v, want %v", keys(files), want)
	}
	for _, frame := range frames {
		if got := head(t, files[frame], 8); !bytes.Equal(got, pngSignature) {
			t.Errorf("%s is not a PNG: %x", frame, got)
		}
	}
	if got := head(t, files["video/video.mp4"], 12); string(got[4:8]) != "ftyp" {
		t.Errorf("video.mp4 has no MP4 header: %x", got)
	}
	record := user.do("GET", fmt.Sprintf("/3d/renders/%v", renderID), nil, 200)
	if record["job_id"] != render["id"] || record["name"] != "e2e-cube" {
		t.Errorf("render record %v", record)
	}
	videoResult := video["result"].(map[string]any)
	if videoResult["frames"] != 4.0 || !strings.HasSuffix(videoResult["video"].(string), "/video/video.mp4") {
		t.Errorf("video result %v", videoResult)
	}

	// The previews: one PNG per view, a render of the catalog with the first view as thumbnail.
	views := user.outputs(gltfJob["id"].(string))
	if want := []string{"view_0001.png", "view_0002.png", "view_0003.png"}; !slices.Equal(keys(views), want) {
		t.Fatalf("gltf-preview outputs %v, want %v", keys(views), want)
	}
	for name, link := range views {
		if got := head(t, link, 8); !bytes.Equal(got, pngSignature) {
			t.Errorf("%s is not a PNG: %x", name, got)
		}
	}
	previewResult := previews["result"].(map[string]any)
	if previewResult["views"] != 3.0 || !strings.HasSuffix(previewResult["thumbnail"].(string), "view_0001.png") {
		t.Errorf("gltf-preview result %v", previewResult)
	}

	// What the agent did: slots from the backend, every container sandboxed, no GPU asked for.
	data, _ := os.ReadFile(agentLog)
	log := string(data)
	if !strings.Contains(log, "tasks_limit=2") {
		t.Errorf("the agent did not take tasks_limit=2 from the backend:\n%s", tail(agentLog))
	}
	var started []string
	for _, line := range strings.Split(log, "\n") {
		if strings.Contains(line, "starting container") {
			started = append(started, line)
		}
	}
	if len(started) != 4 { // two render chunks, one encode, one preview
		t.Errorf("%d containers started, want 4:\n%s", len(started), strings.Join(started, "\n"))
	}
	ffmpeg := 0
	for _, line := range started {
		if strings.Contains(line, ffmpegImage) {
			ffmpeg++
		}
		if !strings.Contains(line, "--network none") || !strings.Contains(line, "--read-only") {
			t.Errorf("container without the sandbox: %s", line)
		}
		if strings.Contains(line, "--gpus") {
			t.Errorf("CPU job asked for a GPU: %s", line)
		}
	}
	if ffmpeg != 1 {
		t.Errorf("%d ffmpeg containers, want 1", ffmpeg)
	}
}
