//go:build linux

package usage

import (
	"os"
	"strconv"
	"strings"
)

// clock ticks per second of /proc/<pid>/stat times (USER_HZ, 100 on every Linux the agent targets)
const clockTicks = 100

// processTree reads root and its descendants from /proc.
func processTree(root int) []process {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	parents := map[int]int{}
	stats := map[int]procStat{}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		data, err := os.ReadFile("/proc/" + entry.Name() + "/stat")
		if err != nil {
			continue // ended meanwhile
		}
		st, ok := ParseProcStat(string(data))
		if !ok {
			continue
		}
		parents[pid] = st.ppid
		stats[pid] = st
	}
	var procs []process
	for pid := range descendants(root, parents) {
		st := stats[pid]
		procs = append(procs, process{
			PID:        pid,
			CPUSeconds: float64(st.utime+st.stime) / clockTicks,
			RSSBytes:   st.rssPages * int64(os.Getpagesize()),
		})
	}
	return procs
}

type procStat struct {
	ppid         int
	utime, stime int64
	rssPages     int64
}

// ParseProcStat reads ppid, utime, stime and rss of a /proc/<pid>/stat line. The command name
// (field 2) may hold spaces and parentheses, so fields are counted after its last ")".
func ParseProcStat(line string) (procStat, bool) {
	end := strings.LastIndexByte(line, ')')
	if end < 0 {
		return procStat{}, false
	}
	fields := strings.Fields(line[end+1:])
	// after ")": state(3) ppid(4) ... utime(14) stime(15) ... rss(24)
	if len(fields) < 22 {
		return procStat{}, false
	}
	at := func(field int) int64 {
		value, _ := strconv.ParseInt(fields[field-3], 10, 64)
		return value
	}
	return procStat{ppid: int(at(4)), utime: at(14), stime: at(15), rssPages: at(24)}, true
}
