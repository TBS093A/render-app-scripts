//go:build !linux && !windows

package usage

// processTree is not implemented here: native attempts report no usage on this OS.
func processTree(int) []process { return nil }
