//go:build windows

package sysinfo

import (
	"os"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

var (
	kernel32               = syscall.NewLazyDLL("kernel32.dll")
	procGlobalMemoryStatus = kernel32.NewProc("GlobalMemoryStatusEx")
	procGetSystemTimes     = kernel32.NewProc("GetSystemTimes")
)

type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

type fileTime struct {
	LowDateTime  uint32
	HighDateTime uint32
}

func (ft fileTime) uint64() uint64 {
	return (uint64(ft.HighDateTime) << 32) | uint64(ft.LowDateTime)
}

func memory() (total, available int64) {
	var st memoryStatusEx
	st.Length = uint32(unsafe.Sizeof(st))
	r, _, _ := procGlobalMemoryStatus.Call(uintptr(unsafe.Pointer(&st)))
	if r == 0 {
		return 0, 0
	}
	// Return KiB to match Linux MemInfo units.
	return int64(st.TotalPhys / 1024), int64(st.AvailPhys / 1024)
}

func cpuModel() string {
	if id := strings.TrimSpace(os.Getenv("PROCESSOR_IDENTIFIER")); id != "" {
		return id
	}
	return runtime.GOARCH
}

func hostIDs() (euid, egid int) {
	// Windows has no POSIX numeric UID/GID; 0 maps cleanly to sandbox.DefaultUser when needed.
	return 0, 0
}

func readCPUTimes() (busy, total uint64, ok bool) {
	var idle, kernel, user fileTime
	r, _, _ := procGetSystemTimes.Call(
		uintptr(unsafe.Pointer(&idle)),
		uintptr(unsafe.Pointer(&kernel)),
		uintptr(unsafe.Pointer(&user)),
	)
	if r == 0 {
		return 0, 0, false
	}
	idleTicks := idle.uint64()
	totalTicks := kernel.uint64() + user.uint64()
	if totalTicks < idleTicks {
		return 0, 0, false
	}
	return totalTicks - idleTicks, totalTicks, totalTicks > 0
}
