package workspace

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func write(t *testing.T, path, content string) {
	t.Helper()
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestOutputFilesSkipSymlinks(t *testing.T) {
	out := t.TempDir()
	write(t, filepath.Join(out, "b", "frame.png"), "x")
	write(t, filepath.Join(out, "a.png"), "x")
	_ = os.Symlink("/etc/passwd", filepath.Join(out, "leak"))
	files := OutputFiles(out)
	if len(files) != 2 || files[0].Name != "a.png" || files[1].Name != "b/frame.png" {
		t.Fatalf("%+v", files)
	}
}

func TestSettledFilesWaitForWritesAndSkipWhatWasUploaded(t *testing.T) {
	out := t.TempDir()
	write(t, filepath.Join(out, "ckpt", "step_1.pt"), "1")
	write(t, filepath.Join(out, "other.pt"), "x")
	found := SettledFiles(out, []string{"ckpt", "../escape"}, map[string]Stamp{}, time.Now().Add(time.Second))
	if len(found) != 1 || found[0].Name != "ckpt/step_1.pt" {
		t.Fatalf("%+v", found)
	}
	uploaded := map[string]Stamp{found[0].Name: found[0].Stamp}
	if again := SettledFiles(out, []string{"ckpt"}, uploaded, time.Now().Add(time.Second)); len(again) != 0 {
		t.Fatal("an unchanged file was synced again")
	}
	if fresh := SettledFiles(out, []string{"ckpt"}, map[string]Stamp{}, time.Now().Add(-time.Hour)); len(fresh) != 0 {
		t.Fatal("a file still being written was synced")
	}
}
