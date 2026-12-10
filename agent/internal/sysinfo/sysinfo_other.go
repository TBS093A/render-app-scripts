//go:build !linux && !windows

package sysinfo

import (
	"os"
	"runtime"
)

func memory() (total, available int64) {
	return 0, 0
}

func cpuModel() string {
	return runtime.GOARCH
}

func hostIDs() (euid, egid int) {
	return os.Geteuid(), os.Getegid()
}

func readCPUTimes() (busy, total uint64, ok bool) {
	return 0, 0, false
}
