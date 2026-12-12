//go:build linux

package usage

import (
	"os"
	"testing"
)

func TestParseProcStatSkipsACommandNameWithSpacesAndParens(t *testing.T) {
	line := "4321 (python3 (serve) x) S 4300 4321 4300 0 -1 4194560 100 0 0 0 250 50 0 0 20 0 3 0 1000 123456789 2048 18446744073709551615"
	st, ok := ParseProcStat(line)
	if !ok || st.ppid != 4300 || st.utime != 250 || st.stime != 50 || st.rssPages != 2048 {
		t.Fatalf("got %+v ok=%v", st, ok)
	}
	if _, ok := ParseProcStat("garbage"); ok {
		t.Fatal("a line without a command name is rejected")
	}
}

func TestProcessTreeFindsThisTestProcess(t *testing.T) {
	procs := processTree(os.Getpid())
	if len(procs) == 0 || procs[0].RSSBytes <= 0 {
		t.Fatalf("procs %+v", procs)
	}
}
