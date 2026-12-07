package sysinfo

import "testing"

func TestParseNvidiaSMI(t *testing.T) {
	gpus := ParseNvidiaSMI("0, NVIDIA GeForce RTX 4090, 24564, 1200, 37\n1, Tesla T4, 15360, [N/A], [N/A]\n")
	if len(gpus) != 2 {
		t.Fatal(gpus)
	}
	a, b := gpus[0], gpus[1]
	if *a.Index != 0 || a.Name != "NVIDIA GeForce RTX 4090" || a.Memory != 24564 || *a.MemoryUsed != 1200 || *a.Utilization != 37 {
		t.Fatalf("%+v", a)
	}
	if b.Name != "Tesla T4" || b.Memory != 15360 || b.MemoryUsed != nil || b.Utilization != nil {
		t.Fatalf("%+v", b)
	}
}

func TestProcFiles(t *testing.T) {
	total, available := MemInfo("MemTotal:       32768000 kB\nMemFree: 1 kB\nMemAvailable:   16384000 kB\n")
	if total != 32768000 || available != 16384000 {
		t.Fatal(total, available)
	}
	busy, all := CPUTimes("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3\n")
	if busy != 150 || all != 1000 {
		t.Fatal(busy, all)
	}
}
