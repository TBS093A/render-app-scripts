package runner

import (
	"runtime"
	"strings"
)

// The native runner has no container boundary, so a workload must never inherit the agent's own
// environment wholesale: XGPU_SERVER_TOKEN (and any other XGPU_* setting) would let a job act as
// the node. Only the host variables a process needs to start, find tools, libraries and drivers are
// passed through; everything the workload itself needs comes from the assignment's env.

// nativeHostEnvAllowlist lists host variables a native workload may inherit (compared
// case-insensitively, as Windows does).
var nativeHostEnvAllowlist = map[string]struct{}{
	// POSIX basics
	"PATH": {}, "HOME": {}, "USER": {}, "LOGNAME": {}, "SHELL": {}, "LANG": {}, "LANGUAGE": {}, "TZ": {},
	"TMPDIR": {}, "TEMP": {}, "TMP": {}, "XDG_RUNTIME_DIR": {}, "XDG_CACHE_HOME": {},
	// shared libraries, GPU drivers and toolkits
	"LD_LIBRARY_PATH": {}, "CUDA_HOME": {}, "CUDA_PATH": {}, "ROCM_PATH": {}, "HIP_PATH": {},
	"VK_ICD_FILENAMES": {}, "VK_DRIVER_FILES": {},
	// Windows process essentials
	"SYSTEMROOT": {}, "SYSTEMDRIVE": {}, "WINDIR": {}, "COMSPEC": {}, "PATHEXT": {}, "OS": {},
	"USERPROFILE": {}, "USERNAME": {}, "APPDATA": {}, "LOCALAPPDATA": {}, "PROGRAMDATA": {},
	"PROGRAMFILES": {}, "PROGRAMFILES(X86)": {}, "PROGRAMW6432": {}, "COMMONPROGRAMFILES": {},
	"NUMBER_OF_PROCESSORS": {}, "PROCESSOR_ARCHITECTURE": {},
}

// nativeEnvDenyPrefixes are never inherited from the host (the agent's own configuration, its
// server token included). The assignment env may still set XGPU_ATTEMPT_ID, XGPU_RANK, etc.
var nativeEnvDenyPrefixes = []string{"XGPU_"}

func envKey(entry string) string {
	key, _, _ := strings.Cut(entry, "=")
	return key
}

func nativeEnvDenied(key string) bool {
	upper := strings.ToUpper(key)
	for _, prefix := range nativeEnvDenyPrefixes {
		if strings.HasPrefix(upper, prefix) {
			return true
		}
	}
	return false
}

func nativeEnvAllowed(key string) bool {
	if key == "" || nativeEnvDenied(key) {
		return false
	}
	upper := strings.ToUpper(key)
	if _, ok := nativeHostEnvAllowlist[upper]; ok {
		return true
	}
	return strings.HasPrefix(upper, "LC_")
}

// filterHostEnv keeps only allowlisted host variables (KEY=value entries, order preserved).
func filterHostEnv(base []string) []string {
	out := make([]string, 0, len(base))
	for _, entry := range base {
		if nativeEnvAllowed(envKey(entry)) {
			out = append(out, entry)
		}
	}
	return out
}

// sameEnvKey compares variable names the way the host OS does.
func sameEnvKey(a, b string) bool {
	if runtime.GOOS == "windows" {
		return strings.EqualFold(a, b)
	}
	return a == b
}
