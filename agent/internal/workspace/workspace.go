// Package workspace manages the attempt directory on the host: created, handed to the container
// user, listed, removed.
package workspace

import (
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/TBS093A/render-app-scripts/agent/internal/attempt"
	"github.com/TBS093A/render-app-scripts/agent/internal/sandbox"
)

func Prepare(p attempt.Paths) error {
	if err := os.MkdirAll(p.Work, 0o755); err != nil {
		return err
	}
	if p.OutputDir != "" {
		return os.MkdirAll(p.OutputDir, 0o755)
	}
	return nil
}

// HandOver gives the attempt directory to the container user. Only a root agent needs (and may)
// do it; otherwise the container runs as the agent's own user (sandbox.ResolveUser).
func HandOver(p attempt.Paths, user *sandbox.User) error {
	if user == nil || os.Geteuid() != 0 {
		return nil
	}
	return filepath.WalkDir(p.Root, func(path string, _ fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		return os.Lchown(path, user.UID, user.GID)
	})
}

// File is a regular file of the output directory with its "/"-separated name relative to it.
type File struct{ Path, Name string }

// OutputFiles lists the regular files under dir, sorted for stable uploads. Symlinks are skipped:
// a container must not make the agent upload files from outside its directory.
func OutputFiles(dir string) []File {
	var files []File
	_ = filepath.WalkDir(dir, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || !entry.Type().IsRegular() {
			return nil // unreadable entries, directories, symlinks and devices
		}
		rel, err := filepath.Rel(dir, path)
		if err == nil {
			files = append(files, File{Path: path, Name: filepath.ToSlash(rel)})
		}
		return nil
	})
	sort.Slice(files, func(i, j int) bool { return files[i].Name < files[j].Name })
	return files
}

func Remove(p attempt.Paths) { _ = os.RemoveAll(p.Root) }

// Stamp identifies a file version: a file changed when its stamp did.
type Stamp struct {
	Size    int64
	ModTime int64 // ns
}

func StampOf(path string) (Stamp, error) {
	info, err := os.Stat(path)
	if err != nil {
		return Stamp{}, err
	}
	return Stamp{info.Size(), info.ModTime().UnixNano()}, nil
}

// Synced is a file to upload while the container runs.
type Synced struct {
	File
	Stamp Stamp
}

// SettledFiles are the files under dirs of the output dir to upload while the container runs:
// new or changed since uploaded, and not modified after olderThan (a file still being written
// waits; scripts should write a checkpoint to a temporary name and rename it). Dirs outside the
// output dir are ignored.
func SettledFiles(outputDir string, dirs []string, uploaded map[string]Stamp, olderThan time.Time) []Synced {
	root, err := filepath.EvalSymlinks(outputDir)
	if err != nil {
		return nil
	}
	var found []Synced
	for _, dir := range dirs {
		base, err := filepath.EvalSymlinks(filepath.Join(outputDir, dir))
		if err != nil {
			continue
		}
		rel, err := filepath.Rel(root, base)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			continue
		}
		for _, f := range OutputFiles(base) {
			name := f.Name
			if rel != "." {
				name = filepath.ToSlash(rel) + "/" + f.Name
			}
			current, err := StampOf(f.Path)
			if err != nil {
				continue
			}
			if uploaded[name] != current && current.ModTime < olderThan.UnixNano() {
				found = append(found, Synced{File{f.Path, name}, current})
			}
		}
	}
	return found
}
